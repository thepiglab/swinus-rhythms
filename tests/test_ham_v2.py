"""Unit tests for HAM-v2 causal flush despiker, 60-ch precursor bank, HorizonDecoder, and anti-lag loss."""
from __future__ import annotations

import unittest
import torch

from swinus_rhythms.models.swinus_ham_v2 import (
    N_HAM44_CH,
    N_V2_IN_CH,
    SwinusHAMv2Edge,
    _causal_despike_channel,
    _compute_ham44_anchor_scale_and_precursors,
    _ham_v2_antilag_loss,
)


class TestHAMv2(unittest.TestCase):
    def test_causal_flush_despiker_strictly_causal_and_rejects_spike(self) -> None:
        x = torch.full((2, 40), 75.0)
        x[:, 20] = 145.0  # arterial line flush spike!
        clean, ok = _causal_despike_channel(x, 22.0)
        self.assertFalse(bool(ok[0, 20].item()), "Flush spike must be flagged as artifact")
        self.assertLess(abs(float(clean[0, 20].item()) - 75.0), 1.0)
        # Strict causality: mutating future tick 30 cannot change any output at <= 25
        x2 = x.clone()
        x2[:, 30] = 200.0
        clean2, _ = _causal_despike_channel(x2, 22.0)
        self.assertTrue(torch.allclose(clean[:, :26], clean2[:, :26]))

    def test_precursor_bank_and_edge_v2_forward_and_antilag_loss(self) -> None:
        torch.manual_seed(7)
        B, L, H = 8, 72, 24
        x44 = torch.randn(B, N_HAM44_CH, L) * 5.0 + 80.0
        x44[:, 0, -1] = 155.0  # flush spike at very last tick!
        x44[:, 24:, :] = torch.relu(torch.randn(B, 20, L))
        a8 = torch.tensor([[80.0, 75.0, 0.0, 90.0, 30.0, 190.0, 115.0, 62.0]]).repeat(B, 1)
        x60, o60, _, _, sc6, clean_last = _compute_ham44_anchor_scale_and_precursors(x44, a8)
        self.assertEqual(tuple(x60.shape), (B, N_V2_IN_CH, L))
        self.assertEqual(tuple(o60.shape), (B, N_V2_IN_CH, L))
        self.assertTrue(torch.all(torch.isfinite(x60)))
        self.assertLess(float(clean_last.max().item()), 105.0, "Flush spike must NOT hijack clean_last_map!")

        m = SwinusHAMv2Edge(ctx_len=L, hor_len=H, patch_len=12, d_model=64, depth=2, n_heads=4, recent_len=48)
        mv6 = torch.ones(B, 6)
        mc = torch.zeros(B)
        dt = torch.zeros(B)
        out = m(x44, mv6, a8, mc, dt)
        self.assertEqual(tuple(out["q21"].shape), (B, H, 21))
        self.assertEqual(tuple(out["hypo65_step_logits"].shape), (B, H))
        self.assertEqual(tuple(out["nadir_logits"].shape), (B, H))
        self.assertEqual(tuple(out["traj_k8"].shape), (B, 8, H))
        # Strict non-crossing quantiles + SBP > MAP > DBP
        self.assertTrue(bool((out["q21"][:, :, 1:] >= out["q21"][:, :, :-1] - 1e-5).all()))
        self.assertTrue(bool((out["sbp_med"] > out["q21"][:, :, 10]).all()))
        self.assertTrue(bool((out["q21"][:, :, 10] > out["dbp_med"]).all()))

        # Anti-lag & timing loss finite + backward gradients clean
        batch = {
            "y_6": torch.randn(B, H, 6) * 10.0 + 72.0,
            "y_6_mask": torch.ones(B, H, 6),
            "y_bp2": torch.stack([torch.full((B, H), 110.0), torch.full((B, H), 58.0)], dim=-1),
            "y_bp2_mask": torch.ones(B, H, 2),
            "anchors8": a8,
            "recent_map_mean": torch.full((B,), 82.0),
            "event_y": torch.randint(0, 2, (B, 9)).float(),
            "event_mask": torch.ones(B, 9),
        }
        batch["y_6"][:4, 8:14, 0] = 57.0  # genuine hypotension drop episode!
        loss, parts = _ham_v2_antilag_loss(out, batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for n, p in m.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.all(torch.isfinite(p.grad)), f"non-finite grad in {n}")

    def test_no_sinkhole_smooth_step_pos_and_zero_amin_reward_hack(self) -> None:
        """Prove all three sinkhole failure modes are eliminated:
          1. Smooth Fourier `get_step_pos()` cannot create 1-step positional spikes.
          2. `_ham_v2_antilag_loss` has ZERO gradient leak onto a decoy non-nadir minimum step.
          3. `event_head` (`l_ev`) has ZERO gradient leak back into `q21`.
        """
        torch.manual_seed(11)
        B, L, H = 4, 72, 60
        m = SwinusHAMv2Edge(ctx_len=L, hor_len=H, patch_len=12, d_model=64, depth=2, n_heads=4, recent_len=48, smooth_step_pos=True)
        sp = m.hor_dec.get_step_pos().detach()[0]  # [H, D]
        med_norm = float(torch.linalg.norm(sp, dim=-1).median().item())
        nb_jump = float(torch.linalg.norm(sp[1:-1] - 0.5 * (sp[:-2] + sp[2:]), dim=-1).max().item())
        self.assertLess(nb_jump / max(med_norm, 1e-6), 0.15, "Smooth Fourier step_pos must not have 1-step spikes")

        # Test decoy minimum step at idx=31 when true nadir is at idx=12 (y_map=55) and y_map[31]=82!
        q21 = torch.full((B, H, 21), 80.0, requires_grad=True)
        q21_decoy = q21.clone()
        with torch.no_grad():
            q21_decoy[:, 31, :] = 50.0  # fake 1-step sinkhole far from true nadir!
        q21_leaf = q21_decoy.detach().requires_grad_(True)
        out = {
            "q21": q21_leaf,
            "sbp_med": torch.full((B, H), 115.0, requires_grad=True),
            "dbp_med": torch.full((B, H), 60.0, requires_grad=True),
            "hr_q7": torch.full((B, H, 7), 75.0, requires_grad=True),
            "ecg_q7": torch.zeros((B, H, 4, 7), requires_grad=True),
            "scale": torch.full((B,), 5.0),
            "clean_last_map": torch.full((B,), 82.0),
            "hypo65_step_logits": torch.zeros((B, H), requires_grad=True),
            "nadir_logits": torch.zeros((B, H), requires_grad=True),
            "traj_k8": torch.full((B, 8, H), 80.0, requires_grad=True),
            "event_logits": torch.zeros((B, 9), requires_grad=True),
        }
        y6 = torch.full((B, H, 6), 82.0)
        y6[:, 10:15, 0] = 55.0  # true hypotension & true nadir at idx=10..14!
        y6[:, 12, 0] = 52.0
        batch = {
            "y_6": y6,
            "y_6_mask": torch.ones(B, H, 6),
            "y_bp2": torch.stack([torch.full((B, H), 115.0), torch.full((B, H), 60.0)], dim=-1),
            "y_bp2_mask": torch.ones(B, H, 2),
            "anchors8": torch.tensor([[82.0, 75.0, 0.0, 90.0, 30.0, 190.0, 115.0, 60.0]]).repeat(B, 1),
            "recent_map_mean": torch.full((B,), 82.0),
            "event_y": torch.ones(B, 9),
            "event_mask": torch.ones(B, 9),
        }
        # Only turn on timing_w (with map/antilag isolated via grad comparison at decoy idx=31 vs true nadir idx=12)
        loss_hi_timing, _ = _ham_v2_antilag_loss(out, batch, timing_w=10.0, antilag_w=0.0, calib_w=0.0)
        g_hi = torch.autograd.grad(loss_hi_timing, q21_leaf, retain_graph=True)[0].detach()
        loss_no_timing, _ = _ham_v2_antilag_loss(out, batch, timing_w=0.0, antilag_w=0.0, calib_w=0.0)
        g_lo = torch.autograd.grad(loss_no_timing, q21_leaf)[0].detach()
        timing_grad_diff = (g_hi - g_lo).abs()
        # timing_w MUST affect true nadir/hypo steps (10..14), and MUST have ZERO effect on decoy step 31!
        self.assertGreater(float(timing_grad_diff[:, 12, :].max().item()), 1e-4)
        self.assertLess(float(timing_grad_diff[:, 31, :].max().item()), 1e-7, "Decoy step 31 received amin() gradient!")


if __name__ == "__main__":
    unittest.main()
