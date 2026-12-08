"""Unit tests for `Swinus Rhythms HAM-v3` (Known-Future Clinician Actuators + Rolling Phase-Alignment)."""
from __future__ import annotations

import unittest

import torch

from swinus_rhythms.models.swinus_ham_v2 import N_HAM44_CH, SwinusHAMv2Edge, _ham_v2_antilag_loss
from swinus_rhythms.models.swinus_ham_v3 import (
    KNOWN_FUTURE_12_IDX,
    N_FUT_CTRL,
    SwinusHAMv3Edge,
    _ham_v3_rolling_phase_loss,
)


class TestHAMv3(unittest.TestCase):
    def test_zero_leakage_known_future_indices(self) -> None:
        # Must NEVER include vitals/ECG (0..23) or patient response channels (EXP_AGENT=30, BIS=34/35, PIP=37, CO=40, SVV=41, PI=42, ICP=43)!
        forbidden = set(range(0, 24)) | {30, 34, 35, 37, 40, 41, 42, 43}
        self.assertTrue(set(KNOWN_FUTURE_12_IDX).isdisjoint(forbidden))
        self.assertEqual(len(KNOWN_FUTURE_12_IDX), 12)

    def test_warm_start_from_v2_and_past_only_identity(self) -> None:
        torch.manual_seed(7)
        v2 = SwinusHAMv2Edge(ctx_len=48, hor_len=24, patch_len=12, d_model=64, depth=2, n_heads=4, recent_len=32, drop=0.0).eval()
        v3 = SwinusHAMv3Edge(ctx_len=48, hor_len=24, patch_len=12, d_model=64, depth=2, n_heads=4, recent_len=32, drop=0.0).eval()
        miss, unexp = v3.load_state_dict(v2.state_dict(), strict=False)
        self.assertEqual(len(unexp), 0)
        self.assertTrue(all(k.startswith("fut_ctrl_net.") for k in miss))

        B, L, H = 2, 48, 24
        x44 = 80.0 + torch.randn(B, N_HAM44_CH, L) * 5.0
        mv6 = torch.ones(B, 6)
        a8 = torch.tensor([[80.0, 75.0, 0.01, 90.0, 32.0, 190.0, 120.0, 62.0]] * B)
        mc = torch.zeros(B)
        dt = torch.zeros(B)
        fc_nan = torch.full((B, N_FUT_CTRL, H), float("nan"))

        with torch.no_grad():
            o2 = v2(x44, mv6, a8, mc, dt)
            o3_none = v3(x44, mv6, a8, mc, dt, fut_ctrl=None)
            o3_nan = v3(x44, mv6, a8, mc, dt, fut_ctrl=fc_nan)

        for key in ("q21", "sbp_med", "dbp_med", "hr_q7", "ecg_q7", "hypo65_step_logits", "nadir_logits", "traj_k8", "event_logits"):
            self.assertLess((o2[key] - o3_none[key]).abs().max().item(), 1e-6, f"mismatch on {key} (None)")
            self.assertLess((o2[key] - o3_nan[key]).abs().max().item(), 1e-6, f"mismatch on {key} (all-NaN)")

    def test_causal_future_onset_and_paired_phase_loss_grad(self) -> None:
        torch.manual_seed(11)
        v3 = SwinusHAMv3Edge(ctx_len=48, hor_len=24, patch_len=12, d_model=64, depth=2, n_heads=4, recent_len=32, drop=0.0)
        with torch.no_grad():
            v3.fut_ctrl_net.out_proj.weight.normal_(0.0, 0.05)
            v3.fut_ctrl_net.delta_map_head.weight.normal_(0.0, 0.05)

        # 1. Strictly causal onset inside fut_ctrl_net: changing h >= 12 must NOT affect h < 12!
        v3.eval()
        B, L, H = 4, 48, 24  # 2 rolling pairs!
        x44 = 80.0 + torch.randn(B, N_HAM44_CH, L) * 5.0
        mv6 = torch.ones(B, 6)
        a8 = torch.tensor([[80.0, 75.0, 0.01, 90.0, 32.0, 190.0, 120.0, 62.0]] * B)
        mc = torch.zeros(B)
        dt = torch.zeros(B)
        fc1 = torch.zeros(B, N_FUT_CTRL, H)
        fc2 = fc1.clone()
        fc2[:, 6, 12:] = 8.0  # Vasopressor turned on at step 12!

        with torch.no_grad():
            o1 = v3(x44, mv6, a8, mc, dt, fut_ctrl=fc1)
            o2 = v3(x44, mv6, a8, mc, dt, fut_ctrl=fc2)
        self.assertLess((o1["q21"][:, :12, :] - o2["q21"][:, :12, :]).abs().max().item(), 1e-6)
        self.assertGreater((o1["q21"][:, 12:, :] - o2["q21"][:, 12:, :]).abs().max().item(), 1e-3)

        # 2. Full train step with paired rolling phase-alignment loss
        v3.train()
        out = v3(x44, mv6, a8, mc, dt, fut_ctrl=fc2)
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
            "anchors8": a8,
            "recent_map_mean": torch.full((B,), 80.0),
            "pair_valid": torch.ones(B // 2),
        }
        lv2, _ = _ham_v2_antilag_loss(out, batch)
        lph = _ham_v3_rolling_phase_loss(out, batch)
        loss = lv2 + 0.65 * lph
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(v3.fut_ctrl_net.out_proj.weight.grad)
        self.assertGreater(v3.fut_ctrl_net.out_proj.weight.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
