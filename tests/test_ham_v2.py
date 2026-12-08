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


if __name__ == "__main__":
    unittest.main()
