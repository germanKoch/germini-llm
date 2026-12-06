import copy
import math
import unittest

import torch
from torch.nn import functional as F

from germini_llm.layers import RotaryEmbedding, SparseMoE
from germini_llm.model import GerminiLM, ModelConfig


TINY_CONFIG = ModelConfig(
    vocab_size=32, max_seq_len=8, d_model=16, num_heads=2, num_layers=2, expert_hidden_dim=32
)


class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)

    def test_rope_rotates_adjacent_pairs(self) -> None:
        rope = RotaryEmbedding(head_dim=4, max_seq_len=2)
        vector = torch.tensor([1.0, 0.0, 1.0, 0.0])
        rotated = rope(vector.expand(1, 1, 2, 4))
        torch.testing.assert_close(rotated[0, 0, 0], vector)
        expected = [math.cos(1), math.sin(1), math.cos(0.01), math.sin(0.01)]
        torch.testing.assert_close(rotated[0, 0, 1], torch.tensor(expected))

    def test_sparse_dispatch_matches_weighted_expert_sum(self) -> None:
        moe = SparseMoE(d_model=2, hidden_dim=8, num_experts=4, top_k=2)
        with torch.no_grad():
            moe.router.weight.copy_(torch.tensor([[2, 0], [1, 1], [0, 2], [-4, -4]]))
        x = torch.tensor([[[2.0, 0.0], [0.0, 1.0], [3.0, 0.0]]])
        combined, aux_loss, counts = moe(x)

        # The middle token goes to experts 2 and 1, the other tokens to 0 and 1.
        selected = torch.tensor([[[0, 1], [2, 1], [0, 1]]])
        logits = moe.router(x)
        mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, selected, True)
        weights = logits.masked_fill(~mask, -torch.inf).softmax(-1)
        all_outputs = torch.stack([expert(x) for expert in moe.experts], dim=-2)
        torch.testing.assert_close(combined, (weights.unsqueeze(-1) * all_outputs).sum(-2))
        expected_counts = torch.tensor([2, 3, 1, 0])
        torch.testing.assert_close(counts, expected_counts)
        expected_aux = 4 * (expected_counts / 6 * logits.softmax(-1).mean((0, 1))).sum()
        torch.testing.assert_close(aux_loss, expected_aux)

    def test_compiled_moe_matches_reference_across_routing_patterns(self) -> None:
        reference = SparseMoE(d_model=8, hidden_dim=16, num_experts=4, top_k=2)
        with torch.no_grad():
            reference.router.weight.zero_()
            reference.router.weight[:, 0] = torch.tensor([2.0, 1.0, -1.0, -2.0])
        moe = copy.deepcopy(reference)
        compiled = torch.compile(moe, backend="inductor", fullgraph=True)
        tokens = torch.randn(2, 4, 8)
        probe = torch.randn_like(tokens)
        capture = torch._dynamo.explain(moe)(tokens)
        self.assertEqual((capture.graph_count, capture.graph_break_count), (1, 0))

        # Same shape, different routing. Empty groups occur both before and after live groups.
        for signs in ([1.0] * 4, [-1.0] * 4, [1.0, -1.0, 1.0, -1.0]):
            with self.subTest(signs=signs):
                reference.zero_grad(set_to_none=True)
                moe.zero_grad(set_to_none=True)
                tokens[:, :, 0] = torch.tensor(signs)
                inputs = tokens.clone().requires_grad_()
                ref_inputs = tokens.clone().requires_grad_()
                output, aux, counts = compiled(inputs)

                probs = reference.router(ref_inputs).softmax(-1)
                values, ids = probs.topk(2, dim=-1)
                weights = torch.zeros_like(probs).scatter(-1, ids, values / values.sum(-1, True))
                experts = torch.stack([expert(ref_inputs) for expert in reference.experts], dim=-2)
                expected = (experts * weights.unsqueeze(-1)).sum(-2)
                expected_counts = F.one_hot(ids, num_classes=4).sum(dim=(0, 1, 2))
                expected_aux = 4 * (probs.mean((0, 1)) * expected_counts / ids.numel()).sum()
                torch.testing.assert_close(output, expected)
                torch.testing.assert_close(aux, expected_aux)
                torch.testing.assert_close(counts, expected_counts)

                ((output * probe).sum() + aux).backward()
                ((expected * probe).sum() + expected_aux).backward()
                torch.testing.assert_close(inputs.grad, ref_inputs.grad)
                for actual, ref in zip(moe.parameters(), reference.parameters(), strict=True):
                    torch.testing.assert_close(actual.grad, ref.grad)

    def test_future_tokens_do_not_change_prefix_logits(self) -> None:
        model = GerminiLM(TINY_CONFIG).eval()
        tokens = torch.arange(16).reshape(2, 8)
        changed = tokens.clone()
        changed[:, 4:] += 8
        with torch.no_grad():
            original = model(tokens)
            modified = model(changed)
        torch.testing.assert_close(original.logits[:, :4], modified.logits[:, :4])
        self.assertIsNone(original.loss)
        expected_counts = torch.full((TINY_CONFIG.num_layers,), tokens.numel() * TINY_CONFIG.top_k)
        torch.testing.assert_close(original.expert_counts.sum(-1), expected_counts)

    def test_next_token_loss_and_router_gradients(self) -> None:
        model = GerminiLM(TINY_CONFIG)
        tokens = torch.arange(16).reshape(2, 8)
        labels = tokens.clone()
        labels[0, 3] = -100
        output = model(tokens, labels=labels)
        expected = F.cross_entropy(output.logits[:, :-1].transpose(1, 2), labels[:, 1:])
        torch.testing.assert_close(output.lm_loss, expected)
        expected_total = expected + TINY_CONFIG.aux_loss_weight * output.aux_loss
        torch.testing.assert_close(output.loss, expected_total)

        # The language-model objective alone must train both routing weights and experts.
        output.lm_loss.backward()
        for block, counts in zip(model.blocks, output.expert_counts):
            self.assertGreater(block.moe.router.weight.grad.norm().item(), 0.0)
            for expert, count in zip(block.moe.experts, counts.tolist()):
                if count:
                    self.assertGreater(expert.gate_proj.weight.grad.norm().item(), 0.0)

    def test_single_token_inference_and_context_limit(self) -> None:
        model = GerminiLM(TINY_CONFIG)
        token = torch.zeros(1, 1, dtype=torch.long)
        self.assertEqual(model(token).logits.shape, (1, 1, TINY_CONFIG.vocab_size))
        with self.assertRaises(ValueError):
            model(token, labels=token)
        with self.assertRaises(ValueError):
            model(token.expand(1, TINY_CONFIG.max_seq_len + 1))
