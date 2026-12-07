"""SOAP (ShampoO with Adam in the Preconditioner's eigenbasis) — Vyas et al. (ICLR 2025).

Pure-PyTorch BF16/FP32 implementation with dimension capping (`max_precond_dim=2048`) and optional
L2-SP pretrained-prior trust-region anchoring (`anchor_wd > 0`) so fine-tuned foundation backbones
never drift destructively from their pretrained priors.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor


class SOAPWithAuxAdamW(torch.optim.Optimizer):
    """Single-optimizer 2nd-order SOAP (hidden 2D matrices) + Aux AdamW (1D/embeds/heads)."""

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        lr: float = 3e-4,
        weight_decay: float = 0.02,
        betas: tuple[float, float] = (0.9, 0.95),
        shampoo_beta: float = 0.95,
        eps: float = 1e-8,
        precond_freq: int = 15,
        max_precond_dim: int = 2048,
        anchor_wd: float = 0.0,
    ):
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            shampoo_beta=shampoo_beta,
            eps=eps,
            precond_freq=precond_freq,
            max_precond_dim=max_precond_dim,
            anchor_wd=anchor_wd,
            use_soap=False,
            lr_scale=1.0,
        )
        super().__init__(param_groups, defaults)

    @staticmethod
    def _eigh_orthonormal(M: Tensor, prev_Q: Tensor | None = None, eps: float = 1e-5) -> Tensor:
        Mf = M.float()
        if not torch.isfinite(Mf).all():
            return prev_Q if prev_Q is not None else torch.eye(Mf.shape[0], device=Mf.device, dtype=torch.float32)
        Mf = 0.5 * (Mf + Mf.mT)
        diag_scale = Mf.diagonal().abs().mean().clamp_min(1e-5)
        eye = torch.eye(Mf.shape[0], device=Mf.device, dtype=torch.float32)
        for damp in (eps, 1e-3, 1e-2):
            try:
                _, Q = torch.linalg.eigh(Mf + (damp * diag_scale) * eye)
                if torch.isfinite(Q).all():
                    return Q
            except RuntimeError:
                pass
        # Fallback to CPU LAPACK eigh (avoids cuSOLVER error 999 on degenerate Kronecker factors)
        try:
            _, Q_cpu = torch.linalg.eigh((Mf + (1e-2 * diag_scale) * eye).cpu())
            if torch.isfinite(Q_cpu).all():
                return Q_cpu.to(Mf.device)
        except RuntimeError:
            pass
        return prev_Q if prev_Q is not None else eye

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"]) * float(group.get("lr_scale", 1.0))
            if lr <= 0.0:
                continue
            wd = float(group["weight_decay"])
            anchor_wd = float(group.get("anchor_wd", 0.0))
            beta1, beta2 = group["betas"]
            s_beta = float(group["shampoo_beta"])
            eps = float(group["eps"])
            precond_freq = int(group["precond_freq"])
            max_dim = int(group["max_precond_dim"])

            if group.get("use_soap", False):
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    m, n = p.shape
                    use_L = m <= max_dim
                    use_R = n <= max_dim
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                        state["L"] = torch.zeros((m, m), device=p.device, dtype=torch.float32) if use_L else None
                        state["R"] = torch.zeros((n, n), device=p.device, dtype=torch.float32) if use_R else None
                        state["Q_L"] = torch.eye(m, device=p.device, dtype=torch.float32) if use_L else None
                        state["Q_R"] = torch.eye(n, device=p.device, dtype=torch.float32) if use_R else None
                        if anchor_wd > 0.0:
                            state["p0"] = p.detach().to(torch.bfloat16).clone()

                    state["step"] += 1
                    t = state["step"]
                    gf = g.float()

                    if use_L:
                        state["L"].mul_(s_beta).addmm_(gf, gf.mT, alpha=1.0 - s_beta)
                    if use_R:
                        state["R"].mul_(s_beta).addmm_(gf.mT, gf, alpha=1.0 - s_beta)

                    if t == 1 or (t % precond_freq == 0):
                        Q_L_old = state["Q_L"]
                        Q_R_old = state["Q_R"]
                        if use_L:
                            Q_L_new = self._eigh_orthonormal(state["L"], prev_Q=Q_L_old)
                            rot_L = Q_L_new.mT @ Q_L_old
                            state["exp_avg"] = rot_L @ state["exp_avg"]
                            state["Q_L"] = Q_L_new
                        if use_R:
                            Q_R_new = self._eigh_orthonormal(state["R"], prev_Q=Q_R_old)
                            rot_R = Q_R_old.mT @ Q_R_new
                            state["exp_avg"] = state["exp_avg"] @ rot_R
                            state["Q_R"] = Q_R_new

                    g_rot = gf
                    if use_L:
                        g_rot = state["Q_L"].mT @ g_rot
                    if use_R:
                        g_rot = g_rot @ state["Q_R"]

                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(g_rot, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g_rot, g_rot, value=1.0 - beta2)

                    bc1 = 1.0 - beta1 ** t
                    bc2 = 1.0 - beta2 ** t
                    u_rot = (exp_avg / bc1) / ((exp_avg_sq / bc2).sqrt().add_(eps))

                    u = u_rot
                    if use_L:
                        u = state["Q_L"] @ u
                    if use_R:
                        u = u @ state["Q_R"].mT

                    if anchor_wd > 0.0 and "p0" in state:
                        p.add_(state["p0"].to(p.dtype) - p, alpha=lr * anchor_wd)
                    elif wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(u.to(p.dtype), alpha=-lr)
            else:
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    t = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** t
                    bc2 = 1.0 - beta2 ** t
                    step_size = lr / bc1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss
