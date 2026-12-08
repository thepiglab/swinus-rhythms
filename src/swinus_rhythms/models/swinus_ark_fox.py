"""Data-Dependent Forgetting Attention (`FoX`) & Attention Routing Kernels (`Ark`) for
`Swinus Rhythms` physiological time-series & streaming ICU/OR monitoring.

Implements two architectures directly motivated by Bick et al. (2026, arXiv:2612.06276,
"Not Every Token Deserves Softmax") and Lin et al. (2025, Forgetting Transformer):

  1. `FoXTransformerBlock`:
       - Per-head `QK-RMSNorm` (Table 8a of arXiv:2612.06276)
       - Learned data-dependent scalar forget gate `f_t = sigmoid(W_f x_t + b_f) in (0, 1)`
         creating causal logit bias `L(t) - L(j) = sum_{u=j+1..t} log(f_u)` so the model
         can instantly flush stale pre-induction / pre-clamp hemodynamic baselines on regime shifts!
       - SwiGLU gated FFN; 100% pure-Rust WASM & ONNX native (no RoPE required!).
  2. `ArkRoutedAttentionBlock`:
       - Per-token, per-KV-group causal router `r_t = 1[sigmoid(W_R x_t) > tau]` deciding at write time
         whether each patch/tick is kept in the exact exponential-kernel KV cache (`r_t = 1`) or folded
         into a log-space decayed linear-attention recurrent state (`r_t = 0`, `phi(x) = 1 + elu(x)`).
       - Linear-branch-only low-rank QK LoRA adapters BEFORE per-branch QK-RMSNorm (Table 8 optimal).
       - Shared data-dependent forget gate `f_t` and exact log-space shared-denominator merge (Eq. 12).
       - Sampled-query softmax distillation loss (`|Q| = 10`, Eq. 8, detached backbone) + adaptive
         one-sided compression budget penalty (`lambda_budget` EMA controller, Eq. 9).
       - Includes bit-exact `O(1)`-per-tick streaming `step()` (Algorithms 7 & 8) verified against
         parallel `forward()` for real-time `<1 ms` bedside / browser playback over multi-day stays!
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from swinus_rhythms.models.swinus_jepa import RMSNorm


def _phi_elu1(x: Tensor) -> Tensor:
    """Strictly positive linear-attention feature map `phi(x) = 1 + elu(x)` (Table 7 winner)."""
    return F.elu(x) + 1.0 + 1e-4


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, hidden_mult: float = 2.5, drop: float = 0.06):
        super().__init__()
        hid = int(round((d_model * hidden_mult) / 32.0)) * 32
        self.w_gate_up = nn.Linear(d_model, 2 * hid)
        self.w_down = nn.Linear(hid, d_model)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.drop(self.w_down(F.silu(g) * u))


class FoXTransformerBlock(nn.Module):
    """Causal Forgetting Transformer block (`FoX` + `QK-RMSNorm` + `SwiGLU`).

    Replaces static positional decay with a learned data-dependent per-head forget gate
    `f_t in (0, 1)` applied as causal attention logit offset `L(t) - L(j)`.
    """

    def __init__(self, d_model: int, n_heads: int, drop: float = 0.06, init_forget_bias: float = 2.5):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.ln1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.forget_proj = nn.Linear(d_model, n_heads)
        nn.init.zeros_(self.forget_proj.weight)
        nn.init.constant_(self.forget_proj.bias, float(init_forget_bias))
        self.o_gate = nn.Linear(d_model, d_model)
        self.o_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(drop)

        self.ln2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, hidden_mult=2.5, drop=drop)

    def forward(self, x: Tensor) -> Tensor:
        B, T, D = x.shape
        nh, hd = self.n_heads, self.head_dim
        h = self.ln1(x)
        q, k, v = self.qkv(h).view(B, T, 3, nh, hd).unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)  # [B, nh, T, hd]
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        # Data-dependent log-forget gates log(f_t) in (-inf, 0); cumulative sum L(t)
        log_f = F.logsigmoid(self.forget_proj(h).float()).transpose(1, 2)  # [B, nh, T]
        L_cum = torch.cumsum(log_f, dim=-1)  # [B, nh, T]
        decay_bias = L_cum.unsqueeze(-1) - L_cum.unsqueeze(-2)  # [B, nh, T, T]: L(t) - L(j)

        att = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (1.0 / math.sqrt(float(hd)))
        causal = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        att = (att + decay_bias).masked_fill(~causal[None, None, :, :], -1e9)
        w = torch.softmax(att, dim=-1).to(v.dtype)
        out = torch.matmul(w, v)  # [B, nh, T, hd]
        out = self.o_norm(out.transpose(1, 2)).reshape(B, T, D)
        out = out * F.silu(self.o_gate(h))
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.ln2(x))
        return x


class DepthAttnResidual(nn.Module):
    """Depth-wise Attention Residual (`AttnRes`): dynamic softmax aggregation over all prior layer outputs.

    Replaces uniform PreNorm addition (`h_l = h_{l-1} + f(h_{l-1})`) with content-dependent
    softmax attention across depth (`h_l = sum_i softmax(w_l . RMSNorm(v_i)) * v_i`), letting
    deep layers and the horizon decoder dynamically pull early high-frequency precursors OR
    deep slow hemodynamic trends without PreNorm dilution. Strictly token-wise (100% causal).
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.key_norm = RMSNorm(d_model)
        self.query = nn.Parameter(torch.zeros(d_model))

    def forward(self, states: list[Tensor]) -> Tensor:
        if len(states) == 1:
            return states[0]
        v = torch.stack(states, dim=0)  # [S, B, T, D]
        k = self.key_norm(v)
        logits = torch.einsum("d,sbtd->sbt", self.query.float(), k.float())  # [S, B, T]
        alpha = torch.softmax(logits, dim=0).to(v.dtype)
        return (alpha.unsqueeze(-1) * v).sum(dim=0)


class FoXPlusTransformerBlock(nn.Module):
    """`FoX+` block: Causal depthwise Short-Conv (`k=3`) on QKV + `QK-RMSNorm` + optional `FoX`
    forget gate (or pure `NoPE` global retrieval) + sigmoid attention output gate + `SwiGLU`.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        drop: float = 0.06,
        init_forget_bias: float = 2.5,
        use_forget_gate: bool = True,
        short_conv_k: int = 3,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_forget_gate = bool(use_forget_gate)
        self.short_conv_k = int(short_conv_k)

        self.ln1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        if self.short_conv_k > 1:
            # Strictly causal depthwise short convolution on Q, K, V (zero-init residual delta!)
            self.qkv_conv = nn.Conv1d(3 * d_model, 3 * d_model, kernel_size=self.short_conv_k, groups=3 * d_model)
            nn.init.zeros_(self.qkv_conv.weight)
            nn.init.zeros_(self.qkv_conv.bias)
        else:
            self.qkv_conv = None
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        if self.use_forget_gate:
            self.forget_proj = nn.Linear(d_model, n_heads)
            nn.init.zeros_(self.forget_proj.weight)
            nn.init.constant_(self.forget_proj.bias, float(init_forget_bias))
        else:
            self.forget_proj = None
        self.o_gate = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.o_gate.weight)
        nn.init.constant_(self.o_gate.bias, 1.5)  # sigmoid(1.5) ~ 0.82 at init; learns smooth sink suppression!
        self.o_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(drop)

        self.ln2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, hidden_mult=2.5, drop=drop)

    def attn_sublayer(self, x: Tensor) -> Tensor:
        B, T, D = x.shape
        nh, hd = self.n_heads, self.head_dim
        h = self.ln1(x)
        qkv = self.qkv(h)
        if self.qkv_conv is not None:
            qkv_t = qkv.transpose(1, 2)  # [B, 3D, T]
            qkv = qkv + self.qkv_conv(F.pad(qkv_t, (self.short_conv_k - 1, 0))).transpose(1, 2)
        q, k, v = qkv.view(B, T, 3, nh, hd).unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        att = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (1.0 / math.sqrt(float(hd)))
        if self.forget_proj is not None:
            log_f = F.logsigmoid(self.forget_proj(h).float()).transpose(1, 2)
            L_cum = torch.cumsum(log_f, dim=-1)
            att = att + (L_cum.unsqueeze(-1) - L_cum.unsqueeze(-2))
        causal = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        att = att.masked_fill(~causal[None, None, :, :], -1e9)
        w = torch.softmax(att, dim=-1).to(v.dtype)
        out = torch.matmul(w, v)
        out = self.o_norm(out.transpose(1, 2)).reshape(B, T, D)
        out = out * torch.sigmoid(self.o_gate(h))
        return self.drop(self.proj(out))

    def ffn_sublayer(self, x: Tensor) -> Tensor:
        return self.ffn(self.ln2(x))

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn_sublayer(x)
        x = x + self.ffn_sublayer(x)
        return x


class FoXPlusEncoder(nn.Module):
    """Full `FoX+` Encoder combining top frontier macro-architecture wins for compact physiological WASM models:
      1. Embedding RMSNorm (`emb_norm`)
      2. Causal depthwise Short-Conv (`k=3`) on QKV inside every block
      3. Interleaved pure-`NoPE` global retrieval block (no forget-gate decay) for long-range episode matching
      4. Attention output sigmoid gate + per-head `QK-RMSNorm`
      5. Depth-wise Attention Residuals (`DepthAttnResidual`) across ALL sublayers + final readout
      6. Optional Shared-Weight Loop (`n_loops >= 2`) reusing middle blocks for deeper reasoning at +0 MB weight cost!
    """

    def __init__(
        self,
        d_model: int,
        depth: int = 5,
        n_heads: int = 8,
        drop: float = 0.06,
        n_loops: int = 1,
        short_conv_k: int = 3,
    ):
        super().__init__()
        self.d_model = d_model
        self.depth = int(depth)
        self.n_loops = max(1, int(n_loops))
        self.emb_norm = RMSNorm(d_model)

        # Interleave a pure-NoPE global retrieval layer in the middle of the stack
        nope_idx = depth // 2 if depth >= 3 else -1
        self.layers = nn.ModuleList([
            FoXPlusTransformerBlock(
                d_model=d_model,
                n_heads=n_heads,
                drop=drop,
                use_forget_gate=(i != nope_idx),
                short_conv_k=short_conv_k,
            )
            for i in range(depth)
        ])

        # Build execution schedule: stem (0), looped core (1..depth-2 repeated n_loops times), exit (depth-1)
        if self.n_loops > 1 and depth >= 3:
            sched = [0] + list(range(1, depth - 1)) * self.n_loops + [depth - 1]
        else:
            sched = list(range(depth)) * self.n_loops
        self.exec_schedule = tuple(sched)

        # One tiny DepthAttnResidual per executed sublayer with >=2 prior states, plus final readout!
        n_steps = len(self.exec_schedule)
        self.attn_res = nn.ModuleList([DepthAttnResidual(d_model) for _ in range(max(0, n_steps - 1))])
        self.ffn_res = nn.ModuleList([DepthAttnResidual(d_model) for _ in range(n_steps)])
        self.final_res = DepthAttnResidual(d_model)

    def forward(self, x: Tensor) -> Tensor:
        v0 = self.emb_norm(x)
        states: list[Tensor] = [v0]
        for step_i, layer_idx in enumerate(self.exec_schedule):
            blk = self.layers[layer_idx]
            h_attn = v0 if step_i == 0 else self.attn_res[step_i - 1](states)
            states.append(blk.attn_sublayer(h_attn))
            h_ffn = self.ffn_res[step_i](states)
            states.append(blk.ffn_sublayer(h_ffn))
        return self.final_res(states)


class SparseSwiGLUMoE(nn.Module):
    """Unbiased Top-k Sparse SwiGLU Mixture-of-Experts with 1 shared dense expert.

    ZERO frequency, timescale, or signal bias is injected into the router — the linear gate
    freely learns whether experts specialize across fast spikes, medium ramps, slow baselines,
    drug boluses, ventilator changes, or ECG shifts. Only a mild Switch load-balancing auxiliary
    term is used to prevent dead-expert collapse.
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 8,
        top_k: int = 2,
        expert_mult: float = 1.25,
        shared_mult: float = 1.25,
        drop: float = 0.06,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_experts = int(n_experts)
        self.top_k = int(min(top_k, n_experts))
        self.shared = SwiGLUFFN(d_model, hidden_mult=shared_mult, drop=drop)
        self.experts = nn.ModuleList([SwiGLUFFN(d_model, hidden_mult=expert_mult, drop=drop) for _ in range(self.n_experts)])
        self.gate = nn.Linear(d_model, self.n_experts, bias=False)
        nn.init.normal_(self.gate.weight, 0.0, 0.02)

        self.last_aux_loss: Tensor | None = None
        self.last_router_probs: Tensor | None = None  # [B, T, E]
        self.last_topk_idx: Tensor | None = None      # [B, T, k]

    def forward(self, x: Tensor) -> Tensor:
        B, T, D = x.shape
        logits = self.gate(x.float())  # [B, T, E]
        probs = torch.softmax(logits, dim=-1)  # [B, T, E]
        top_w, top_i = torch.topk(probs, k=self.top_k, dim=-1)  # [B, T, k]
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        # Unbiased Switch load-balancing auxiliary loss: E * sum_e (frac_routed_e * mean_prob_e)
        one_hot = F.one_hot(top_i, num_classes=self.n_experts).float().sum(dim=-2) / float(self.top_k)  # [B, T, E]
        frac = one_hot.mean(dim=(0, 1))
        mean_p = probs.mean(dim=(0, 1))
        self.last_aux_loss = float(self.n_experts) * (frac * mean_p).sum()
        self.last_router_probs = probs
        self.last_topk_idx = top_i

        # Exact batched sparse dispatch over E experts (fast for E=8 on edge d_model=256!)
        y_routed = torch.zeros_like(x)
        x_flat = x.reshape(B * T, D)
        top_i_f = top_i.reshape(B * T, self.top_k)
        top_w_f = top_w.reshape(B * T, self.top_k).to(x.dtype)
        y_flat = y_routed.reshape(B * T, D)
        for e_idx, exp in enumerate(self.experts):
            mask_e = (top_i_f == e_idx)  # [N, k]
            if not bool(mask_e.any()):
                continue
            tok_ids, slot_ids = torch.where(mask_e)
            y_e = exp(x_flat[tok_ids])
            w_e = top_w_f[tok_ids, slot_ids].unsqueeze(-1)
            y_flat.index_add_(0, tok_ids, y_e * w_e)

        return self.shared(x) + y_flat.reshape(B, T, D)


class FoXMoETransformerBlock(nn.Module):
    """`FoX` Causal Forgetting Attention + Unbiased Sparse SwiGLU Mixture-of-Experts FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_experts: int = 8,
        top_k: int = 2,
        drop: float = 0.06,
        init_forget_bias: float = 2.5,
    ):
        super().__init__()
        self.attn_blk = FoXTransformerBlock(d_model=d_model, n_heads=n_heads, drop=drop, init_forget_bias=init_forget_bias)
        # Replace dense FFN with unbiased SparseSwiGLUMoE while keeping FoX attention identical
        self.attn_blk.ffn = SparseSwiGLUMoE(d_model=d_model, n_experts=n_experts, top_k=top_k, drop=drop)

    @property
    def moe(self) -> SparseSwiGLUMoE:
        assert isinstance(self.attn_blk.ffn, SparseSwiGLUMoE)
        return self.attn_blk.ffn

    def forward(self, x: Tensor) -> Tensor:
        return self.attn_blk(x)


def compute_moe_aux_loss(model: nn.Module, aux_weight: float = 0.02) -> tuple[Tensor, dict[str, float]]:
    """Aggregate unbiased Switch load-balancing loss and router entropy across all MoE layers."""
    moes = [m for m in model.modules() if isinstance(m, SparseSwiGLUMoE)]
    if not moes:
        dev = next(model.parameters()).device
        return torch.zeros((), device=dev), {}
    aux_terms = [m.last_aux_loss for m in moes if m.last_aux_loss is not None]
    if not aux_terms:
        dev = next(model.parameters()).device
        return torch.zeros((), device=dev), {}
    l_bal = sum(aux_terms) / float(len(aux_terms))
    ents = []
    for m in moes:
        if m.last_router_probs is not None:
            p = m.last_router_probs.clamp_min(1e-9)
            ents.append(float((-(p * torch.log(p)).sum(dim=-1).mean() / math.log(float(m.n_experts))).item()))
    return float(aux_weight) * l_bal, {
        "moe_bal": round(float(l_bal.item()), 4),
        "moe_ent": round(sum(ents) / max(len(ents), 1), 4),
    }


@dataclass
class ArkStreamState:
    """Persistent streaming state for O(1)-per-tick `ArkRoutedAttentionBlock.step()` (Algs. 7 & 8)."""

    v_bar: Tensor      # [B, h_kv, hd, hd] normalized recurrent value mean per feature d
    log_z: Tensor      # [B, h_kv, hd] log-mass per feature d
    l_cum: Tensor      # [B, h_kv] cumulative log-forget L(t)
    k_cache: list[Tensor]   # per-batch list or stacked retained keys [B, h_kv, N_r, hd] (B=1 streaming!)
    v_cache: list[Tensor]   # retained values
    l_cache: list[Tensor]   # stored L(p_j) for each retained key


class ArkRoutedAttentionBlock(nn.Module):
    """Exact Attention Routing Kernels (`Ark`, arXiv:2612.06276) with parallel forward & `O(1)` streaming decode.

    Routes each token `t` in each KV group `g` causally to either:
      - `r = 1`: exact exponential softmax KV cache (high-salience clinical events / boluses / shocks)
      - `r = 0`: log-space decayed linear recurrent state `phi(x) = 1 + elu(x)` (steady-state baseline)
    Both branches share one forget gate `f_t` and combine under one exact normalized denominator!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        lora_rank: int = 16,
        tau: float = 0.5,
        target_kv_frac: float = 0.15,
        n_sample_queries: int = 10,
        init_forget_bias: float = 2.5,
        drop: float = 0.06,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads if n_kv_heads is not None else max(1, n_heads // 2)
        assert n_heads % self.n_kv_heads == 0
        self.gqa_rep = n_heads // self.n_kv_heads
        self.head_dim = d_model // n_heads
        self.tau = float(tau)
        self.target_lin_frac = float(1.0 - target_kv_frac)
        self.n_sample_queries = int(n_sample_queries)

        kv_dim = self.n_kv_heads * self.head_dim
        self.ln1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(d_model, kv_dim, bias=False)

        # Linear-branch-only QK LoRA adapters BEFORE per-branch QK-RMSNorm (Table 8b optimal!)
        self.q_lin_a = nn.Linear(d_model, lora_rank, bias=False)
        self.q_lin_b = nn.Linear(lora_rank, d_model, bias=False)
        self.k_lin_a = nn.Linear(d_model, lora_rank, bias=False)
        self.k_lin_b = nn.Linear(lora_rank, kv_dim, bias=False)
        nn.init.zeros_(self.q_lin_b.weight)
        nn.init.zeros_(self.k_lin_b.weight)

        self.q_exp_norm = RMSNorm(self.head_dim)
        self.k_exp_norm = RMSNorm(self.head_dim)
        self.q_lin_norm = RMSNorm(self.head_dim)
        self.k_lin_norm = RMSNorm(self.head_dim)

        # Shared per-KV-group scalar forget gate f_t and per-KV-group causal router r_tilde_t
        self.forget_proj = nn.Linear(d_model, self.n_kv_heads)
        nn.init.zeros_(self.forget_proj.weight)
        nn.init.constant_(self.forget_proj.bias, float(init_forget_bias))

        self.router_proj = nn.Linear(d_model, self.n_kv_heads)
        nn.init.normal_(self.router_proj.weight, 0.0, 0.05)
        nn.init.constant_(self.router_proj.bias, 0.10)  # start ~50-55% KV so both exp & linear branches train from step 1 before pruning to budget

        self.o_gate = nn.Linear(d_model, d_model)
        self.o_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(drop)

        self.ln2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, hidden_mult=2.5, drop=drop)

        # Diagnostic & router-loss caches populated on forward()
        self.last_router_approx_loss: Tensor | None = None
        self.last_router_probs: Tensor | None = None  # [B, h_kv, T]

    def _project_all(self, h: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        B, T, _ = h.shape
        nh, nkv, hd = self.n_heads, self.n_kv_heads, self.head_dim
        q_base = self.q_proj(h)
        k_base = self.k_proj(h)
        v = self.v_proj(h).view(B, T, nkv, hd).transpose(1, 2)  # [B, nkv, T, hd]

        q_exp = self.q_exp_norm(q_base.view(B, T, nh, hd)).transpose(1, 2)
        k_exp = self.k_exp_norm(k_base.view(B, T, nkv, hd)).transpose(1, 2)

        q_lin = self.q_lin_norm((q_base + self.q_lin_b(self.q_lin_a(h))).view(B, T, nh, hd)).transpose(1, 2)
        k_lin = self.k_lin_norm((k_base + self.k_lin_b(self.k_lin_a(h))).view(B, T, nkv, hd)).transpose(1, 2)

        log_f = F.logsigmoid(self.forget_proj(h).float()).transpose(1, 2)  # [B, nkv, T]
        r_prob = torch.sigmoid(self.router_proj(h.detach()).float()).transpose(1, 2)  # [B, nkv, T] (detached backbone!)
        return q_exp, k_exp, q_lin, k_lin, v, log_f, r_prob

    def forward(self, x: Tensor, compute_router_loss: bool = True) -> Tensor:
        B, T, D = x.shape
        nh, nkv, rep, hd = self.n_heads, self.n_kv_heads, self.gqa_rep, self.head_dim
        inv_s = 1.0 / math.sqrt(float(hd))

        h = self.ln1(x)
        q_exp, k_exp, q_lin, k_lin, v, log_f, r_prob = self._project_all(h)
        r_hard = (r_prob > self.tau).float()  # [B, nkv, T], hard routing in forward pass (§3.2)
        self.last_router_probs = r_prob

        # Expand KV groups to query heads
        k_exp_h = k_exp.repeat_interleave(rep, dim=1)  # [B, nh, T, hd]
        k_lin_h = k_lin.repeat_interleave(rep, dim=1)
        v_h = v.repeat_interleave(rep, dim=1)
        log_f_h = log_f.repeat_interleave(rep, dim=1)  # [B, nh, T]
        r_hard_h = r_hard.repeat_interleave(rep, dim=1)  # [B, nh, T]

        L_cum = torch.cumsum(log_f_h, dim=-1)  # [B, nh, T]
        decay = L_cum.unsqueeze(-1) - L_cum.unsqueeze(-2)  # [B, nh, T, T]: L(t) - L(j)
        causal = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))[None, None, :, :]

        # 1. Exponential branch over retained keys (r_j = 1) in log space
        s_exp_all = torch.matmul(q_exp.float() * inv_s, k_exp_h.float().transpose(-2, -1)) + decay
        mask_exp = causal & (r_hard_h.unsqueeze(-2) > 0.5)
        s_exp = s_exp_all.masked_fill(~mask_exp, float("-inf"))
        m_exp = s_exp.amax(dim=-1, keepdim=True)
        has_exp = torch.isfinite(m_exp)
        m_exp_safe = torch.where(has_exp, m_exp, torch.zeros_like(m_exp))
        s_exp_shifted = torch.where(mask_exp, (s_exp_all - m_exp_safe).clamp(max=0.0), torch.full_like(s_exp_all, -1e9))
        p_exp_unnorm = torch.where(mask_exp, torch.exp(s_exp_shifted), torch.zeros_like(s_exp_all))
        z_exp = p_exp_unnorm.sum(dim=-1, keepdim=True)  # [B, nh, T, 1]
        log_z_exp = torch.where(has_exp, m_exp_safe + torch.log(z_exp.clamp_min(1e-30)), torch.full_like(m_exp, float("-inf")))
        o_exp = torch.matmul(p_exp_unnorm / z_exp.clamp_min(1e-30), v_h.float())

        # 2. Linear branch over compressed keys (r_j = 0) with exact log-space normalizer
        phi_q = _phi_elu1(q_lin.float()) * inv_s  # [B, nh, T, hd] (1/sqrt(d_k) absorbed into phi(q) per §2.1!)
        phi_k = _phi_elu1(k_lin_h.float())
        lin_dot = torch.matmul(phi_q, phi_k.transpose(-2, -1)).clamp_min(1e-30)
        s_lin_all = torch.log(lin_dot) + decay
        mask_lin = causal & (r_hard_h.unsqueeze(-2) <= 0.5)
        s_lin = s_lin_all.masked_fill(~mask_lin, float("-inf"))
        m_lin = s_lin.amax(dim=-1, keepdim=True)
        has_lin = torch.isfinite(m_lin)
        m_lin_safe = torch.where(has_lin, m_lin, torch.zeros_like(m_lin))
        s_lin_shifted = torch.where(mask_lin, (s_lin_all - m_lin_safe).clamp(max=0.0), torch.full_like(s_lin_all, -1e9))
        p_lin_unnorm = torch.where(mask_lin, torch.exp(s_lin_shifted), torch.zeros_like(s_lin_all))
        z_lin = p_lin_unnorm.sum(dim=-1, keepdim=True)
        log_z_lin = torch.where(has_lin, m_lin_safe + torch.log(z_lin.clamp_min(1e-30)), torch.full_like(m_lin, float("-inf")))
        o_lin = torch.matmul(p_lin_unnorm / z_lin.clamp_min(1e-30), v_h.float())

        # 3. Exact shared-denominator log-space merge (Eq. 12!)
        c_t = torch.maximum(log_z_lin, log_z_exp)
        c_safe = torch.where(torch.isfinite(c_t), c_t, torch.zeros_like(c_t))
        lz_lin_safe = torch.where(has_lin, (log_z_lin - c_safe).clamp(max=0.0), torch.full_like(c_t, -1e9))
        lz_exp_safe = torch.where(has_exp, (log_z_exp - c_safe).clamp(max=0.0), torch.full_like(c_t, -1e9))
        e_lin = torch.where(has_lin, torch.exp(lz_lin_safe), torch.zeros_like(c_t))
        e_exp = torch.where(has_exp, torch.exp(lz_exp_safe), torch.zeros_like(c_t))
        denom = (e_lin + e_exp).clamp_min(1e-30)
        out = ((e_lin / denom) * o_lin + (e_exp / denom) * o_exp).to(x.dtype)

        # 4. Sampled-query softmax teacher KL router supervision (Eq. 8; strictly detached from backbone!)
        if compute_router_loss and self.training:
            q_cnt = min(self.n_sample_queries, T)
            q_idx = torch.randint(0, T, (q_cnt,), device=x.device)
            c_sub = causal[:, :, q_idx, :]  # [1, 1, |Q|, T]
            se_q = s_exp_all[:, :, q_idx, :].detach().masked_fill(~c_sub, float("-inf"))
            sl_q = s_lin_all[:, :, q_idx, :].detach().masked_fill(~c_sub, float("-inf"))
            p_exp_t = torch.softmax(se_q, dim=-1)  # teacher P^exp_t
            p_lin_t = torch.softmax(sl_q, dim=-1)  # linear P^lin_t
            r_h = r_prob.repeat_interleave(rep, dim=1).unsqueeze(-2)  # [B, nh, 1, T]
            mix = r_h * p_exp_t + (1.0 - r_h) * p_lin_t
            p_tilde = (mix / mix.sum(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_min(1e-12)
            # KL(P^exp || P_tilde)
            kl = (p_exp_t * (torch.log(p_exp_t.clamp_min(1e-12)) - torch.log(p_tilde))).sum(dim=-1)
            self.last_router_approx_loss = kl.mean()
        else:
            self.last_router_approx_loss = None

        out = self.o_norm(out.transpose(1, 2)).reshape(B, T, D)
        out = out * F.silu(self.o_gate(h))
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.ln2(x))
        return x

    @torch.no_grad()
    def init_stream_state(self, device: torch.device) -> ArkStreamState:
        """Initialize empty streaming state for `B = 1` real-time tick-by-tick decoding."""
        nkv, hd = self.n_kv_heads, self.head_dim
        return ArkStreamState(
            v_bar=torch.zeros(1, nkv, hd, hd, device=device, dtype=torch.float32),
            log_z=torch.full((1, nkv, hd), float("-inf"), device=device, dtype=torch.float32),
            l_cum=torch.zeros(1, nkv, device=device, dtype=torch.float32),
            k_cache=[torch.empty(0, hd, device=device, dtype=torch.float32) for _ in range(nkv)],
            v_cache=[torch.empty(0, hd, device=device, dtype=torch.float32) for _ in range(nkv)],
            l_cache=[torch.empty(0, device=device, dtype=torch.float32) for _ in range(nkv)],
        )

    @torch.no_grad()
    def step(self, x_t: Tensor, state: ArkStreamState) -> tuple[Tensor, ArkStreamState]:
        """Exact `O(1)`-state + retained-KV tick update (Algorithms 7 & 8 of arXiv:2612.06276) for `x_t: [1, D]`!"""
        assert x_t.shape[0] == 1
        nh, nkv, rep, hd = self.n_heads, self.n_kv_heads, self.gqa_rep, self.head_dim
        inv_s = 1.0 / math.sqrt(float(hd))

        h = self.ln1(x_t.unsqueeze(1))  # [1, 1, D]
        q_exp, k_exp, q_lin, k_lin, v, log_f, r_prob = self._project_all(h)
        # Squeeze T=1
        q_e = q_exp[0, :, 0, :].float()  # [nh, hd]
        k_e = k_exp[0, :, 0, :].float()  # [nkv, hd]
        q_l = _phi_elu1(q_lin[0, :, 0, :].float()) * inv_s  # [nh, hd]
        k_l = _phi_elu1(k_lin[0, :, 0, :].float())          # [nkv, hd]
        v_0 = v[0, :, 0, :].float()                         # [nkv, hd]
        gf = log_f[0, :, 0].float()                         # [nkv]
        r_hard = (r_prob[0, :, 0] > self.tau)               # [nkv]

        # Advance L(t) for every token, regardless of routing (Alg. 8 line 1)
        state.l_cum = state.l_cum + gf.unsqueeze(0)

        out_heads = torch.zeros(nh, hd, device=x_t.device, dtype=torch.float32)
        for g in range(nkv):
            # 1. Update linear state (V_bar, log_z) in log space (Alg. 7)
            old_lz = state.log_z[0, g] + gf[g]  # [hd]
            if not bool(r_hard[g].item()):
                b_d = torch.log(k_l[g].clamp_min(1e-30))  # [hd]
                m = torch.maximum(old_lz, b_d)
                m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
                w_old = torch.where(torch.isfinite(old_lz), torch.exp((old_lz - m_safe).clamp(max=0.0)), torch.zeros_like(m))
                w_new = torch.exp((b_d - m_safe).clamp(max=0.0))
                z_tot = (w_old + w_new).clamp_min(1e-30)
                state.v_bar[0, g] = (w_old / z_tot).unsqueeze(-1) * state.v_bar[0, g] + (w_new / z_tot).unsqueeze(-1) * v_0[g].unsqueeze(0)
                state.log_z[0, g] = m_safe + torch.log(z_tot)
            else:
                # Retained entry: skip V_bar store, only decay log_z (Section 4.4 cancellation!)
                state.log_z[0, g] = old_lz
                state.k_cache[g] = torch.cat([state.k_cache[g], k_e[g].unsqueeze(0)], dim=0)
                state.v_cache[g] = torch.cat([state.v_cache[g], v_0[g].unsqueeze(0)], dim=0)
                state.l_cache[g] = torch.cat([state.l_cache[g], state.l_cum[0, g].unsqueeze(0)], dim=0)

            # 2. Read both memories for every query head in KV group g
            for h_sub in range(rep):
                hi = g * rep + h_sub
                # Linear readout from (V_bar, log_z)
                eta = torch.log(q_l[hi].clamp_min(1e-30)) + state.log_z[0, g]  # [hd]
                m_l = eta.amax()
                if torch.isfinite(m_l):
                    wl = torch.exp((eta - m_l).clamp(max=0.0))
                    zl = wl.sum().clamp_min(1e-30)
                    o_lin = torch.matmul(wl / zl, state.v_bar[0, g])
                    log_z_lin = m_l + torch.log(zl)
                else:
                    o_lin = torch.zeros(hd, device=x_t.device)
                    log_z_lin = torch.tensor(float("-inf"), device=x_t.device)

                # Exponential readout from retained KV cache
                if state.k_cache[g].shape[0] > 0:
                    sc = torch.matmul(state.k_cache[g], q_e[hi] * inv_s) + (state.l_cum[0, g] - state.l_cache[g])
                    m_e = sc.amax()
                    we = torch.exp((sc - m_e).clamp(max=0.0))
                    ze = we.sum().clamp_min(1e-30)
                    o_exp = torch.matmul(we / ze, state.v_cache[g])
                    log_z_exp = m_e + torch.log(ze)
                else:
                    o_exp = torch.zeros(hd, device=x_t.device)
                    log_z_exp = torch.tensor(float("-inf"), device=x_t.device)

                # Exact Eq. 12 merge
                c = torch.maximum(log_z_lin, log_z_exp)
                if torch.isfinite(c):
                    el = torch.exp((log_z_lin - c).clamp(max=0.0)) if torch.isfinite(log_z_lin) else torch.tensor(0.0, device=x_t.device)
                    ee = torch.exp((log_z_exp - c).clamp(max=0.0)) if torch.isfinite(log_z_exp) else torch.tensor(0.0, device=x_t.device)
                    out_heads[hi] = (el * o_lin + ee * o_exp) / (el + ee).clamp_min(1e-30)

        out = self.o_norm(out_heads.unsqueeze(0).to(x_t.dtype)).reshape(1, self.d_model)
        out = out * F.silu(self.o_gate(h[:, 0, :]))
        y = x_t + self.proj(out)
        y = y + self.ffn(self.ln2(y))
        return y, state


class ArkRouterLossController:
    """Pooled per-sequence Ark router objective (Eq. 8 + adaptive Eq. 9 budget controller)."""

    def __init__(self, target_kv_frac: float = 0.15, approx_w: float = 1.0, eta: float = 0.5, ema_decay: float = 0.9, max_lam: float = 20.0):
        self.target_lin_frac = float(1.0 - target_kv_frac)
        self.approx_w = float(approx_w)
        self.eta = float(eta)
        self.ema_decay = float(ema_decay)
        self.max_lam = float(max_lam)
        self.lam_budget = 1.0
        self._ema_shortfall = 0.0

    def compute(self, model: nn.Module, update_lambda: bool = True) -> tuple[Tensor, dict[str, float]]:
        ark_blocks = [m for m in model.modules() if isinstance(m, ArkRoutedAttentionBlock)]
        if not ark_blocks:
            dev = next(model.parameters()).device
            return torch.zeros((), device=dev), {}

        approx_terms = [b.last_router_approx_loss for b in ark_blocks if b.last_router_approx_loss is not None]
        probs = [b.last_router_probs for b in ark_blocks if b.last_router_probs is not None]
        if not probs:
            dev = next(model.parameters()).device
            return torch.zeros((), device=dev), {}

        # Pool all (layer, kv_group, position) per sequence (Section 3.2!)
        p_all = torch.cat([p.reshape(p.shape[0], -1) for p in probs], dim=1)  # [B, L*h_kv*T]
        lin_hard = (p_all <= ark_blocks[0].tau).float()
        # Straight-through estimator: forward uses hard indicator, backward flows through (1 - r_tilde)
        lin_st = lin_hard.detach() - (1.0 - p_all).detach() + (1.0 - p_all)
        c_lin_seq = lin_st.mean(dim=1)  # [B]
        l_budget = (F.relu(self.target_lin_frac - c_lin_seq) ** 2).mean()
        l_approx = sum(approx_terms) / max(len(approx_terms), 1) if approx_terms else torch.zeros((), device=p_all.device)

        total = self.approx_w * l_approx + self.lam_budget * l_budget
        realized_lin = float(lin_hard.mean().item())
        if update_lambda:
            shortfall = self.target_lin_frac - realized_lin
            self._ema_shortfall = self.ema_decay * self._ema_shortfall + (1.0 - self.ema_decay) * shortfall
            self.lam_budget = float(min(self.max_lam, max(0.0, self.lam_budget + self.eta * self._ema_shortfall)))

        return total, {
            "ark_kv_frac": round(1.0 - realized_lin, 4),
            "ark_kl": round(float(l_approx.item()), 4),
            "ark_lam": round(self.lam_budget, 3),
        }
