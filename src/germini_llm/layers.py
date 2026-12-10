import torch
from torch import Tensor, nn
from torch.nn import functional as F


class RotaryEmbedding(nn.Module):
    """Apply RoPE to adjacent pairs in a tensor of shape (batch, heads, time, dim)."""

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10_000.0) -> None:
        super().__init__()
        if head_dim < 2 or head_dim % 2:
            raise ValueError("RoPE requires a positive, even head dimension")
        frequencies = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        angles = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), frequencies)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        length = x.size(-2)
        if length > self.cos.size(0):
            raise ValueError("Input exceeds the configured context length")
        cos = self.cos[:length].to(x.dtype)
        sin = self.sin[:length].to(x.dtype)
        even, odd = x[..., 0::2], x[..., 1::2]
        rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
        return rotated.flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, max_seq_len: int) -> None:
        super().__init__()
        if num_heads < 1 or d_model % num_heads:
            raise ValueError("d_model must be divisible by a positive num_heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor: # x: b, t, d
        batch, length, width = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.num_heads, self.head_dim) # b, t, 3, num_heads, head_dim
        query, key, value = qkv.unbind(dim=2) # b, t, num_heads, head_dim
        context = F.scaled_dot_product_attention( # transpose, потому что scaled_dot_product вдоль последних двух
            self.rope(query.transpose(1, 2)),
            self.rope(key.transpose(1, 2)),
            value.transpose(1, 2),
            is_causal=True,
        )
        return self.out_proj(context.transpose(1, 2).reshape(batch, length, width))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SparseMoE(nn.Module):
    """Route each token to its top-k experts without dropping any assignments."""

    def __init__(self, d_model: int, hidden_dim: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be between 1 and num_experts")
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList(
            SwiGLU(d_model, hidden_dim) for _ in range(num_experts)
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]: # b, t, d
        tokens = x.reshape(-1, x.size(-1)) # b*t, d
        router_logits = self.router(tokens) # b*t, num_expert
        probabilities = F.softmax(router_logits, dim=-1, dtype=torch.float32) # b*t, num_expert
        weights, expert_ids = probabilities.topk(self.top_k, dim=-1) # b*t, k
        # A top-1 gate keeps its probability so it still receives a language-model gradient.
        if self.top_k > 1:
            weights = weights / weights.sum(dim=-1, keepdim=True)

        # A sorted assignment list always has tokens * top_k rows, including when
        # some experts are empty. Equal consecutive offsets describe empty experts.
        flat_ids = expert_ids.flatten()
        counts = flat_ids.new_zeros(len(self.experts))
        counts.scatter_add_(0, flat_ids, torch.ones_like(flat_ids))
        order = flat_ids.argsort(stable=True)
        token_ids = order // self.top_k
        offsets = counts.cumsum(0, dtype=torch.int32)
        expert_inputs = tokens.index_select(0, token_ids).to(router_logits.dtype)

        # Pack existing parameters for the two grouped projections. Their names
        # and shapes in model and optimizer checkpoints stay the same.
        gate_up_weights = [
            projection.weight
            for expert in self.experts
            for projection in (expert.gate_proj, expert.up_proj)
        ]
        gate_up = torch.stack(gate_up_weights).reshape(len(self.experts), -1, tokens.size(-1))
        down = torch.stack([expert.down_proj.weight for expert in self.experts])
        gate, up = _grouped_linear(expert_inputs, gate_up, offsets).chunk(2, dim=-1)
        expert_output = _grouped_linear(F.silu(gate) * up, down, offsets)

        weighted = expert_output * weights.flatten().index_select(0, order).unsqueeze(-1)
        combined = torch.zeros_like(tokens).index_add(0, token_ids, weighted.to(tokens.dtype))

        # The assignment fractions sum to one even when each token selects two experts.
        fractions = counts / expert_ids.numel()
        aux_loss = len(self.experts) * (fractions * probabilities.mean(dim=0)).sum()
        return combined.reshape_as(x), aux_loss, counts


def _grouped_linear(inputs: Tensor, weights: Tensor, offsets: Tensor) -> Tensor:
    """Apply one (out, in) matrix per contiguous group of input rows."""
    if inputs.dtype == torch.float64:
        # grouped_mm has no FP64 kernel. Use only the selected expert matrices
        # for small double-precision reference and gradient checks.
        rows = torch.arange(inputs.size(0), dtype=offsets.dtype, device=inputs.device)
        groups = torch.searchsorted(offsets, rows, right=True)
        return torch.bmm(weights.index_select(0, groups), inputs.unsqueeze(-1)).squeeze(-1)

    # grouped_mm is outside autocast and requires a 16-byte row stride.
    # Model widths in the README are already aligned. Pad smaller test widths.
    weights = weights.to(inputs.dtype)
    alignment = 16 // inputs.element_size()
    pad_in = -inputs.size(-1) % alignment
    num_outputs = weights.size(1)
    pad_out = -num_outputs % alignment
    if pad_in or pad_out:
        inputs = F.pad(inputs, (0, pad_in))
        weights = F.pad(weights, (0, pad_in, 0, pad_out))
    projected = F.grouped_mm(inputs, weights.transpose(1, 2), offs=offsets)
    return projected[:, :num_outputs]
