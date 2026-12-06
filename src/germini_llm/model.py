from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .layers import CausalSelfAttention, SparseMoE


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 8192
    max_seq_len: int = 512
    d_model: int = 512
    num_layers: int = 8
    num_heads: int = 8
    expert_hidden_dim: int = 1024
    num_experts: int = 4
    top_k: int = 2
    aux_loss_weight: float = 0.01

    def __post_init__(self) -> None:
        dimensions = (
            self.vocab_size, self.max_seq_len, self.d_model, self.num_layers, self.expert_hidden_dim
        )
        if min(dimensions) < 1:
            raise ValueError("Model dimensions and layer count must be positive")
        if self.aux_loss_weight < 0:
            raise ValueError("aux_loss_weight must be non-negative")


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = nn.RMSNorm(config.d_model, eps=1e-5)
        self.attn = CausalSelfAttention(config.d_model, config.num_heads, config.max_seq_len)
        self.moe_norm = nn.RMSNorm(config.d_model, eps=1e-5)
        self.moe = SparseMoE(
            config.d_model, config.expert_hidden_dim, config.num_experts, config.top_k
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x = x + self.attn(self.attn_norm(x))
        expert_output, aux_loss, counts = self.moe(self.moe_norm(x))
        return x + expert_output, aux_loss, counts


@dataclass
class CausalLMOutput:
    logits: Tensor
    aux_loss: Tensor  # Unscaled load-balancing loss, averaged over layers.
    expert_counts: Tensor  # (num_layers, num_experts)
    lm_loss: Tensor | None = None
    loss: Tensor | None = None


class GerminiLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(config.num_layers))
        self.final_norm = nn.RMSNorm(config.d_model, eps=1e-5)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, input_ids: Tensor, labels: Tensor | None = None) -> CausalLMOutput:
        """Accept packed (batch, time) token IDs. Labels are unshifted, with -100 ignored."""
        if input_ids.ndim != 2 or input_ids.numel() == 0:
            raise ValueError("input_ids must have shape (batch, time) with nonempty dimensions")
        if input_ids.size(1) > self.config.max_seq_len:
            raise ValueError("Input exceeds the configured context length")
        if labels is not None and (labels.shape != input_ids.shape or input_ids.size(1) < 2):
            raise ValueError("labels must match input_ids and contain at least two positions")

        hidden = self.token_embedding(input_ids)
        layer_losses: list[Tensor] = []
        layer_counts: list[Tensor] = []
        for block in self.blocks:
            hidden, aux_loss, counts = block(hidden)
            layer_losses.append(aux_loss)
            layer_counts.append(counts)
        # The embedding table is also the vocabulary projection.
        logits = F.linear(self.final_norm(hidden), self.token_embedding.weight)
        aux_loss = torch.stack(layer_losses).mean()
        lm_loss = loss = None
        if labels is not None:
            next_logits = logits[:, :-1].reshape(-1, self.config.vocab_size)
            targets = labels[:, 1:].reshape(-1)
            loss_sum = F.cross_entropy(
                next_logits.float(), targets, ignore_index=-100, reduction="sum"
            )
            lm_loss = loss_sum / (targets != -100).sum().clamp_min(1)
            loss = lm_loss + self.config.aux_loss_weight * aux_loss
        return CausalLMOutput(
            logits=logits,
            aux_loss=aux_loss,
            expert_counts=torch.stack(layer_counts),
            lm_loss=lm_loss,
            loss=loss,
        )
