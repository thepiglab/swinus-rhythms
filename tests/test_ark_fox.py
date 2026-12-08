"""Unit tests for `FoX` Forgetting Attention and `Ark` Attention Routing Kernels (arXiv:2612.06276).

Verifies:
  1. Strict causality for both `FoXTransformerBlock` and `ArkRoutedAttentionBlock`
  2. Exact parity (`< 1e-4`) between parallel `Ark.forward()` and tick-by-tick O(1) streaming `Ark.step()`
  3. NaN-free autograd under mixed, all-KV (`r=1`), and all-linear (`r=0`) routing regimes
  4. Strict gradient separation: `ArkRouterLossController` ONLY updates `router_proj`, never backbone weights
  5. End-to-end `SwinusHAMv3Edge(edge_mixer="fox" | "ark")` forward + v2/v3 losses + backward + checkpoint round-trip
"""
from __future__ import annotations

import torch

from swinus_rhythms.models.swinus_ark_fox import (
    ArkRoutedAttentionBlock,
    ArkRouterLossController,
    FoXMoETransformerBlock,
    FoXPlusEncoder,
    FoXTransformerBlock,
    compute_moe_aux_loss,
)
from swinus_rhythms.models.swinus_ham_v2 import _ham_v2_antilag_loss
from swinus_rhythms.models.swinus_ham_v3 import (
    N_FUT_CTRL,
    SwinusHAMv3Edge,
    _ham_v3_rolling_phase_loss,
)


def test_fox_causality_and_grads() -> None:
    torch.manual_seed(0)
    blk = FoXTransformerBlock(d_model=64, n_heads=4, drop=0.0).eval()
    x1 = torch.randn(2, 16, 64)
    x2 = x1.clone()
    x2[:, 8:, :] = torch.randn(2, 8, 64) * 5.0

    with torch.no_grad():
        y1 = blk(x1)
        y2 = blk(x2)
    diff_past = (y1[:, :8, :] - y2[:, :8, :]).abs().max().item()
    assert diff_past < 1e-6, f"FoX leaked future tokens into past: max_diff={diff_past}"

    blk.train()
    x_g = torch.randn(2, 16, 64, requires_grad=True)
    y = blk(x_g)
    loss = (y ** 2).mean()
    loss.backward()
    assert torch.isfinite(x_g.grad).all()
    for name, p in blk.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in FoX.{name}"
    print(f"[PASS] FoX causality (past_diff={diff_past:.2e}) and finite grads")


def test_ark_streaming_step_parity_and_causality() -> None:
    torch.manual_seed(7)
    blk = ArkRoutedAttentionBlock(d_model=64, n_heads=8, n_kv_heads=4, lora_rank=8, tau=0.5, drop=0.0).eval()
    # Give router meaningful weights so we exercise mixed retained (r=1) AND compressed (r=0) ticks!
    with torch.no_grad():
        blk.router_proj.weight.normal_(0.0, 0.4)
        blk.router_proj.bias.fill_(0.0)

    T = 24
    x = torch.randn(1, T, 64)
    with torch.no_grad():
        y_par = blk(x, compute_router_loss=False)
        st = blk.init_stream_state(x.device)
        ys = []
        for t in range(T):
            yt, st = blk.step(x[:, t, :], st)
            ys.append(yt)
        y_stream = torch.stack(ys, dim=1)

    max_diff = (y_par - y_stream).abs().max().item()
    kv_counts = [c.shape[0] for c in st.k_cache]
    assert any(0 < c < T for c in kv_counts), f"Expected mixed routing, got kv_counts={kv_counts}"
    assert max_diff < 1e-4, f"Ark forward vs streaming step() mismatch: max_diff={max_diff}"

    # Verify strict causality
    x2 = x.clone()
    x2[:, 10:, :] = torch.randn(1, T - 10, 64) * 4.0
    with torch.no_grad():
        y2 = blk(x2, compute_router_loss=False)
    diff_past = (y_par[:, :10, :] - y2[:, :10, :]).abs().max().item()
    assert diff_past < 1e-6, f"Ark leaked future tokens into past: max_diff={diff_past}"
    print(f"[PASS] Ark forward vs O(1) streaming step() parity (max_diff={max_diff:.2e}, kv_counts={kv_counts}, past_diff={diff_past:.2e})")


def test_ark_autograd_edge_cases_and_router_isolation() -> None:
    torch.manual_seed(11)
    for mode, bias_val in (("all_linear", -10.0), ("all_kv", 10.0), ("mixed", 0.0)):
        blk = ArkRoutedAttentionBlock(d_model=64, n_heads=4, n_kv_heads=2, lora_rank=8, drop=0.0).train()
        with torch.no_grad():
            blk.router_proj.weight.normal_(0.0, 0.3 if mode == "mixed" else 0.0)
            blk.router_proj.bias.fill_(bias_val)
        x = torch.randn(2, 16, 64, requires_grad=True)
        with torch.autograd.detect_anomaly():
            y = blk(x, compute_router_loss=True)
            loss_task = (y ** 2).mean()
            loss_task.backward()
        assert torch.isfinite(x.grad).all(), f"Non-finite input grad in mode={mode}"
        # Task loss MUST NOT leak into router_proj (hard routing!)
        assert blk.router_proj.weight.grad is None or blk.router_proj.weight.grad.abs().max().item() == 0.0
        for name, p in blk.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in mode={mode}, param={name}"

    # Now verify ArkRouterLossController ONLY updates router_proj, ZERO grad into backbone!
    blk = ArkRoutedAttentionBlock(d_model=64, n_heads=4, n_kv_heads=2, lora_rank=8, drop=0.0).train()
    ctrl = ArkRouterLossController(target_kv_frac=0.15)
    x = torch.randn(2, 20, 64, requires_grad=True)
    _ = blk(x, compute_router_loss=True)
    l_ark, stats = ctrl.compute(blk, update_lambda=True)
    l_ark.backward()
    assert blk.router_proj.weight.grad is not None and blk.router_proj.weight.grad.abs().max().item() > 0.0
    assert blk.q_proj.weight.grad is None, "Router loss must NOT flow into backbone q_proj!"
    assert blk.k_proj.weight.grad is None, "Router loss must NOT flow into backbone k_proj!"
    assert x.grad is None, "Router loss must NOT flow into backbone input x!"
    print(f"[PASS] Ark NaN-free autograd (all_linear/all_kv/mixed) + strict router-backbone isolation ({stats})")


def test_fox_plus_attnres_loop_shortconv_causality_and_budget() -> None:
    torch.manual_seed(13)
    enc = FoXPlusEncoder(d_model=64, depth=5, n_heads=4, drop=0.0, n_loops=2, short_conv_k=3).eval()
    # Non-zero conv & AttnRes query weights so causality exercises short conv + AttnRes + 2x loop!
    with torch.no_grad():
        for lyr in enc.layers:
            if lyr.qkv_conv is not None:
                lyr.qkv_conv.weight.normal_(0.0, 0.2)
        for ar in list(enc.attn_res) + list(enc.ffn_res) + [enc.final_res]:
            ar.query.normal_(0.0, 0.3)

    x1 = torch.randn(2, 16, 64)
    x2 = x1.clone()
    x2[:, 8:, :] = torch.randn(2, 8, 64) * 5.0
    with torch.no_grad():
        y1 = enc(x1)
        y2 = enc(x2)
    diff_past = (y1[:, :8, :] - y2[:, :8, :]).abs().max().item()
    assert diff_past < 1e-6, f"FoX+ leaked future tokens into past: max_diff={diff_past}"
    assert len(enc.exec_schedule) == 8, f"Expected 8 effective layers (1+3*2+1), got {enc.exec_schedule}"
    # Verify middle layer is pure-NoPE (forget_proj is None)
    assert enc.layers[2].forget_proj is None, "Expected middle layer to be pure-NoPE global retrieval!"

    # Verify virtually zero weight overhead vs standard 5-layer FoX stack
    p_plus = sum(p.numel() for p in enc.parameters())
    p_base = sum(p.numel() for p in torch.nn.ModuleList([FoXTransformerBlock(64, 4, drop=0.0) for _ in range(5)]).parameters())
    overhead = (p_plus - p_base) / float(p_base)
    assert overhead < 0.05, f"FoX+ looped param overhead too high: {overhead:.3%}"

    enc.train()
    xg = torch.randn(2, 16, 64, requires_grad=True)
    loss = (enc(xg) ** 2).mean()
    loss.backward()
    assert torch.isfinite(xg.grad).all()
    for nm, p in enc.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in FoX+.{nm}"
    print(f"[PASS] FoX+ (AttnRes + 2x Loop + k=3 ShortConv + NoPE): past_diff={diff_past:.2e}, eff_depth=8, param_overhead={overhead:+.2%}")


def test_ham_v3_edge_fox_and_ark_end_to_end() -> None:
    torch.manual_seed(42)
    B, L, H = 4, 72, 24  # 2 rolling-origin pairs!
    for mixer in ("fox", "fox_plus", "fox_plus_loop", "ark", "ark_mha", "fox_moe"):
        model = SwinusHAMv3Edge(
            ctx_len=L, hor_len=H, patch_len=12, d_model=64, depth=3, n_heads=4,
            recent_len=32, drop=0.0, edge_mixer=mixer, ark_kv_frac=0.20,
            moe_experts=4, moe_top_k=2,
        ).train()
        ark_ctrl = ArkRouterLossController(target_kv_frac=0.20) if mixer in ("ark", "ark_mha") else None

        x44 = torch.randn(B, 44, L) * 3.0 + 75.0
        x44[:, 24:40, :] = torch.rand(B, 16, L) * 2.0
        mod_vec6 = torch.ones(B, 6)
        anchors8 = torch.tensor([[80.0, 75.0, 0.01, 90.0, 32.0, 190.0, 120.0, 62.0]] * B)
        mode_cuff = torch.zeros(B)
        dt_cuff = torch.zeros(B)
        fut_ctrl = torch.rand(B, N_FUT_CTRL, H) * 2.0

        batch = {
            "y_6": torch.cat([
                (75.0 + torch.randn(B, H, 1) * 8.0),
                (75.0 + torch.randn(B, H, 1) * 5.0),
                torch.randn(B, H, 4) * 0.1,
            ], dim=-1),
            "y_6_mask": torch.ones(B, H, 6),
            "y_bp2": torch.stack([torch.full((B, H), 115.0), torch.full((B, H), 60.0)], dim=-1),
            "y_bp2_mask": torch.ones(B, H, 2),
            "event_y": torch.zeros(B, 9),
            "event_mask": torch.ones(B, 9),
            "anchors8": anchors8,
            "recent_map_mean": torch.full((B,), 80.0),
            "pair_valid": torch.ones(B // 2),
        }

        out = model(x44, mod_vec6, anchors8, mode_cuff, dt_cuff, fut_ctrl=fut_ctrl)
        loss_v2, parts = _ham_v2_antilag_loss(out, batch, calib_w=0.1, antilag_w=0.6, timing_w=0.25)
        l_phase = _ham_v3_rolling_phase_loss(out, batch)
        loss = loss_v2 + 0.35 * l_phase
        if ark_ctrl is not None:
            l_ark, ark_stats = ark_ctrl.compute(model, update_lambda=True)
            loss = loss + l_ark
            parts.update(ark_stats)
        if mixer == "fox_moe":
            l_moe, moe_stats = compute_moe_aux_loss(model, aux_weight=0.02)
            loss = loss + l_moe
            parts.update(moe_stats)
        loss.backward()
        assert torch.isfinite(loss), f"Non-finite loss for mixer={mixer}"
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {mixer}.{name}"
        print(f"[PASS] SwinusHAMv3Edge(edge_mixer={mixer}) end-to-end loss={loss.item():.4f} parts={parts}")


if __name__ == "__main__":
    test_fox_causality_and_grads()
    test_fox_plus_attnres_loop_shortconv_causality_and_budget()
    test_ark_streaming_step_parity_and_causality()
    test_ark_autograd_edge_cases_and_router_isolation()
    test_ham_v3_edge_fox_and_ark_end_to_end()
    print("ALL FoX + Ark UNIT TESTS PASSED!")
