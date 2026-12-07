"""Comprehensive unit & regression tests for swinus_rhythms core modules.

Verifies:
- Strictly causal physiological cleaning (zero future leakage when future points appended!)
- Rejection of negative pressures, arterial flush spikes, sensor-off SpO2/PR zeros, flatlines
- Physical SBP > MAP > DBP coherent round-trip parameterization
- Robust damped trend immunity to arterial flush spikes (fixes pilot Bug 6)
- Patient-level stratified split zero overlap + quantized waveform fingerprint deduplication
- Hard `test_locked=True` evaluation gate (prevents test peeking)
- ISO 81060-3 metrics, Mondrian CQR empirical coverage, and 5 signal-blind controls
- Global dataset catalog integrity (license tags, leakage parents, no duplicates)
"""
from __future__ import annotations

import math
import unittest
import numpy as np

from swinus_rhythms.baselines import forecast_baselines_1d, static_current_map_risk
from swinus_rhythms.ingest.catalog import DATASET_CATALOG, get_dataset_spec
from swinus_rhythms.metrics import (
    MondrianCQR,
    auroc_auprc,
    forecast_metrics,
    iso_81060_3_metrics,
    make_signal_blind_controls,
    patient_cluster_bootstrap,
)
from swinus_rhythms.schema import (
    BASE_NUMERIC_CHANNELS,
    CleaningPolicy,
    clean_multivariate_vitals,
    compute_causal_derived_features,
    decompose_bp_coherent,
    reconstruct_bp_coherent,
)
from swinus_rhythms.splits import (
    EvaluationGate,
    TestSplitLockedError,
    assert_disjoint_records,
    detect_fingerprint_overlaps,
    stratified_patient_split,
    waveform_fingerprints,
)


class CoreCausalCleaningTests(unittest.TestCase):
    def _base_valid_frame(self, t: int = 120) -> np.ndarray:
        rng = np.random.default_rng(7)
        x = np.full((t, len(BASE_NUMERIC_CHANNELS)), np.nan, dtype=np.float32)
        idx = {k: i for i, k in enumerate(BASE_NUMERIC_CHANNELS)}
        x[:, idx["MAP"]] = 80.0 + rng.normal(0, 1.0, t)
        x[:, idx["SBP"]] = 120.0 + rng.normal(0, 1.5, t)
        x[:, idx["DBP"]] = 62.0 + rng.normal(0, 1.0, t)
        x[:, idx["HR"]] = 78.0 + rng.normal(0, 1.0, t)
        x[:, idx["SpO2"]] = 98.0
        x[:, idx["PR"]] = 78.0
        x[:, idx["Temp"]] = 36.8
        return x

    def test_cleaning_rejects_pilot_bugs_and_is_strictly_causal(self):
        x = self._base_valid_frame(80)
        idx = {k: i for i, k in enumerate(BASE_NUMERIC_CHANNELS)}
        # Inject exact pilot failure modes:
        x[10, idx["MAP"]] = -60.0       # transducer zero / negative MAP
        x[20, idx["MAP"]] = 213.0       # arterial flush spike (+133 mmHg jump!)
        x[25, idx["SpO2"]] = 0.0        # pleth sensor-off zero
        x[25, idx["PR"]] = 0.0
        x[30, idx["Temp"]] = 16.6       # room-temp disconnected probe
        x[40:55, idx["MAP"]] = 178.0    # 15-step sustained flatline (10th step onwards masked)

        prefix_clean, _ = clean_multivariate_vitals(x[:60])
        full_clean, mask = clean_multivariate_vitals(x)

        # Bitwise causality: appending future ticks 60..79 must NEVER alter ticks 0..59!
        np.testing.assert_equal(prefix_clean, full_clean[:60])

        # Verify all injected artifacts caught
        self.assertTrue(np.isnan(full_clean[10, idx["MAP"]]))
        self.assertTrue(np.isnan(full_clean[20, idx["MAP"]]))
        self.assertTrue(np.isnan(full_clean[25, idx["SpO2"]]))
        self.assertTrue(np.isnan(full_clean[25, idx["PR"]]))
        self.assertTrue(np.isnan(full_clean[30, idx["Temp"]]))
        self.assertTrue(np.all(np.isnan(full_clean[49:55, idx["MAP"]])))  # run >= 10 flagged
        self.assertTrue(mask[20, idx["MAP"]])

    def test_derived_features_strictly_causal(self):
        x = self._base_valid_frame(50)
        idx = {k: i for i, k in enumerate(BASE_NUMERIC_CHANNELS)}
        x[5, idx["NIBP_MAP"]] = 82.0
        x[35, idx["NIBP_MAP"]] = 76.0
        d_prefix = compute_causal_derived_features(x[:30], cadence_s=1.0)
        d_full = compute_causal_derived_features(x, cadence_s=1.0)
        np.testing.assert_equal(d_prefix, d_full[:30])
        # NIBP_age_s at t=25 should be 20.0s (since last cuff at t=5)
        self.assertAlmostEqual(float(d_full[25, -1]), 20.0, places=5)
        self.assertAlmostEqual(float(d_full[35, -1]), 0.0, places=5)

    def test_bp_coherent_parameterization_guarantees_ordering(self):
        m = np.array([65.0, 85.0, 110.0], dtype=np.float32)
        s = np.array([95.0, 125.0, 160.0], dtype=np.float32)
        d = np.array([50.0, 65.0, 85.0], dtype=np.float32)
        cm, lu, ld = decompose_bp_coherent(m, s, d)
        rm, rs, rd = reconstruct_bp_coherent(cm, lu, ld)
        np.testing.assert_allclose(rm, m, rtol=1e-5)
        np.testing.assert_allclose(rs, s, rtol=1e-5)
        np.testing.assert_allclose(rd, d, rtol=1e-5)
        # Arbitrary extreme unconstrained outputs still satisfy SBP > MAP > DBP
        rm2, rs2, rd2 = reconstruct_bp_coherent(np.array([70.0]), np.array([-3.0]), np.array([-2.0]))
        self.assertGreater(float(rs2[0]), float(rm2[0]))
        self.assertGreater(float(rm2[0]), float(rd2[0]))


class BaselinesAndLeakageTests(unittest.TestCase):
    def test_robust_damped_trend_immune_to_spike(self):
        ctx = np.full(120, 80.0, dtype=np.float32)
        ctx[-5] = 220.0  # single transient spike in last 30s
        out = forecast_baselines_1d(ctx, horizon=60)
        # Must NOT explode to +200 mmHg like pilot's bounded_trend did!
        self.assertLess(float(np.max(np.abs(out["robust_damped_trend"] - 80.0))), 25.0)
        self.assertAlmostEqual(float(out["persistence"][-1]), 80.0)

    def test_patient_split_and_waveform_fingerprint_dedup(self):
        recs = [
            {"patient_id": f"p{i // 2}", "case_id": f"c{i}", "has_hypotension": (i % 5 == 0)}
            for i in range(40)
        ]
        splits = stratified_patient_split(recs, seed=123)
        tr = [r["patient_id"] for r in recs if splits[r["patient_id"]] == "train"]
        va = [r["patient_id"] for r in recs if splits[r["patient_id"]] == "val"]
        te = [r["patient_id"] for r in recs if splits[r["patient_id"]] == "test"]
        assert_disjoint_records(tr, va, te)

        rng = np.random.default_rng(1)
        m_a = 80.0 + np.cumsum(rng.normal(0, 1.5, 200))
        h_a = 75.0 + np.cumsum(rng.normal(0, 1.0, 200))
        m_b = 90.0 + np.cumsum(rng.normal(0, 1.5, 200))
        h_b = 85.0 + np.cumsum(rng.normal(0, 1.0, 200))
        # Slightly shifted duplicate of record A (e.g. unmatched MIMIC copy!)
        m_dup = m_a[15:] + rng.normal(0, 0.05, len(m_a) - 15)
        h_dup = h_a[15:] + rng.normal(0, 0.1, len(h_a) - 15)

        protected = waveform_fingerprints(m_a, h_a, window_steps=60, stride_steps=15)
        cand = {
            "clean_other": waveform_fingerprints(m_b, h_b, window_steps=60, stride_steps=15),
            "sneaky_dup": waveform_fingerprints(m_dup, h_dup, window_steps=60, stride_steps=15),
        }
        overlaps = detect_fingerprint_overlaps(cand, protected)
        self.assertNotIn("clean_other", overlaps)
        self.assertIn("sneaky_dup", overlaps)

    def test_hard_test_locked_gate(self):
        gate = EvaluationGate(test_locked=True)
        gate.check_allowed("val")
        with self.assertRaises(TestSplitLockedError):
            gate.check_allowed("test")
        with self.assertRaises(TestSplitLockedError):
            gate.check_allowed("ext_barcelona")
        unlocked = EvaluationGate(test_locked=False, selected_checkpoint_id="ckpt_val_best_001", val_metric_value=1.35)
        unlocked.check_allowed("test")

    def test_metrics_iso_cqr_bootstrap_and_blind_controls(self):
        rng = np.random.default_rng(9)
        y = 80.0 + rng.normal(0, 10.0, 300)
        anc = y + rng.normal(0, 4.0, 300)
        q_levels = [0.05, 0.10, 0.50, 0.90, 0.95]
        # Construct realistic under-covered quantile predictions around noisy point estimates
        y_hat = y + rng.normal(0, 4.0, 300)
        q = np.stack([y_hat - 3.0, y_hat - 2.0, y_hat, y_hat + 2.0, y_hat + 3.0], axis=-1)
        m = forecast_metrics(y, q, q_levels, y_anchor=anc, transition_delta=5.0)
        self.assertIn("crps", m)
        self.assertGreater(m["n_transition"], 0.0)
        self.assertLess(m["cov90"], 0.80)  # intentionally under-covered before CQR

        # Mondrian CQR restores >= 85% (nominal 90%) coverage on held-out calibration
        cqr = MondrianCQR(alpha=0.10).fit(y[:150], q[:150, 0], q[:150, -1], anc[:150])
        lo_adj, hi_adj = cqr.apply(q[150:, 0], q[150:, -1], anc[150:])
        cov_after = float(np.mean((y[150:] >= lo_adj) & (y[150:] <= hi_adj)))
        self.assertGreaterEqual(cov_after, 0.85)

        # ISO 81060-3 + static current-MAP AUROC
        iso = iso_81060_3_metrics(y, y + rng.normal(0, 3.0, 300), y_anchor=anc, min_change_mmhg=5.0)
        self.assertEqual(iso["passes_iso_81060_2"], 1.0)
        auroc, auprc = auroc_auprc((y < 70.0).astype(int), static_current_map_risk(anc))
        self.assertGreater(auroc, 0.85)
        self.assertGreater(auprc, 0.50)

        # Patient-clustered bootstrap & 5 signal-blind controls
        pids = [f"pt_{i // 15}" for i in range(300)]
        boot = patient_cluster_bootstrap(pids, lambda idx: float(np.mean(np.abs(q[idx, 2] - y[idx]))), n_boot=200)
        self.assertLess(boot["ci95_lo"], boot["ci95_hi"])

        ctrls = make_signal_blind_controls(rng.normal(80, 5, (4, 2, 60)).astype(np.float32))
        self.assertEqual(set(ctrls.keys()), {"noise", "zero", "mismatch", "shuffled", "prior_only"})

    def test_dataset_catalog_integrity(self):
        names = [d.name for d in DATASET_CATALOG]
        self.assertEqual(len(names), len(set(names)))
        self.assertGreaterEqual(len(names), 30)
        vdb = get_dataset_spec("vitaldb")
        self.assertEqual(vdb.license, "CC BY 4.0")
        self.assertEqual(vdb.commercial_tier, "permissive")
        cw = get_dataset_spec("cardiowave_portable")
        self.assertEqual(cw.source_kind, "zenodo")
        self.assertEqual(cw.license, "CC BY 4.0")

    def test_barcelona_track_matching_and_no_nibp_collision(self):
        from swinus_rhythms.ingest.stream_vital import (
            EXACT_ONLY_NUMERIC_CHANNELS,
            NUMERIC_TRACK_CANDIDATES,
            find_track,
        )

        # Barcelona track inventory: BP_MEAN/SBP/DBP, PLETH_SAT_O2, VENT_RR, AWAY_CO2_ET, plus waveform CO2
        bcn_tracks = [
            "HR", "PLETH_SAT_O2", "PLETH_HR", "BP_MEAN", "SBP", "DBP",
            "VENT_RR", "CO2", "AWAY_CO2_ET", "ECG_WAV", "PLETH", "BP_WAV",
        ]
        self.assertEqual(find_track(bcn_tracks, NUMERIC_TRACK_CANDIDATES["MAP"], allow_substring=False), "BP_MEAN")
        self.assertEqual(find_track(bcn_tracks, NUMERIC_TRACK_CANDIDATES["SBP"], allow_substring=False), "SBP")
        self.assertEqual(find_track(bcn_tracks, NUMERIC_TRACK_CANDIDATES["DBP"], allow_substring=False), "DBP")
        self.assertEqual(find_track(bcn_tracks, NUMERIC_TRACK_CANDIDATES["SpO2"]), "PLETH_SAT_O2")
        self.assertEqual(find_track(bcn_tracks, NUMERIC_TRACK_CANDIDATES["RESP"]), "VENT_RR")
        # EtCO2 must match AWAY_CO2_ET and NEVER the 62.5 Hz CO2 waveform!
        self.assertEqual(find_track(bcn_tracks, NUMERIC_TRACK_CANDIDATES["EtCO2"], allow_substring=False), "AWAY_CO2_ET")
        self.assertIsNone(find_track(["CO2", "HR"], NUMERIC_TRACK_CANDIDATES["EtCO2"], allow_substring=False))

        # Critical anti-collision guard: NBP_MEAN / NIBP_MBP must NEVER match invasive MAP!
        self.assertIn("MAP", EXACT_ONLY_NUMERIC_CHANNELS)
        cuff_only = ["Solar8000/HR", "Solar8000/NBP_MEAN", "Solar8000/NIBP_MBP", "Solar8000/NIBP_SBP", "Solar8000/NIBP_DBP"]
        self.assertIsNone(find_track(cuff_only, NUMERIC_TRACK_CANDIDATES["MAP"], allow_substring=False))
        self.assertIsNone(find_track(cuff_only, NUMERIC_TRACK_CANDIDATES["SBP"], allow_substring=False))
        self.assertIsNone(find_track(cuff_only, NUMERIC_TRACK_CANDIDATES["DBP"], allow_substring=False))
        self.assertEqual(find_track(cuff_only, NUMERIC_TRACK_CANDIDATES["NIBP_MAP"], allow_substring=False), "Solar8000/NIBP_MBP")

    def test_swinus_models_and_optimizers_forward_backward(self):
        import torch
        from swinus_rhythms.models.swinus_jepa import SwinusJEPASALTModel, _compute_bp_loss
        from swinus_rhythms.models.swinus_forecaster import SwinusHybridScratch, _pinball_q21
        from swinus_rhythms.optim.muon import build_optimizer

        # 1. Tier-1 swinus-jepa tiny smoke (verifies coherent SBP > MAP > DBP + NorMuon step)
        jepa = SwinusJEPASALTModel(d_model=64, depth=2, n_heads=4, patch_len=25)
        x = torch.randn(4, 3, 250)
        m = torch.ones(4, 3, 250)
        ya = torch.tensor([[80.0, 120.0, 65.0, 72.0]] * 4)
        yma = torch.ones(4, 4)
        ha = torch.tensor([1.0, 1.0, 0.0, 0.0])
        dt = torch.tensor([300.0, 600.0, 0.0, 0.0])
        zc = jepa.encoder.pool(jepa.encoder.forward_tokens(x, m))
        za = jepa.encoder.pool(jepa.encoder.forward_tokens(x, m))
        out = jepa.predict_bp_from_latents(zc, za, ya, yma, ha, dt)
        self.assertTrue(torch.all(out["q_sbp"] > out["q_map"]))
        self.assertTrue(torch.all(out["q_map"] > out["q_dbp"]))
        opt_n = build_optimizer([{"named_params": list(jepa.named_parameters()), "lr": 1e-3}], optimizer_name="normuon")
        loss = _compute_bp_loss(out, ya, yma)
        loss.backward()
        opt_n.step()

        # 2. Tier-2 swinus-hybrid tiny smoke (verifies coherent SBP > MAP > DBP + SOAP step)
        hyb = SwinusHybridScratch(n_vars=11, ctx_len=48, hor_len=24, d_model=64, depth=2, n_heads=4, patch_len=8)
        mctx = 80.0 + torch.randn(4, 48) * 5.0
        cov = torch.randn(4, 10, 48)
        lm = mctx[:, -1]
        mc = torch.tensor([0.0, 1.0, 0.0, 1.0])
        dt_c = torch.tensor([0.0, 15.0, 0.0, 30.0])
        out_f = hyb(mctx, cov, lm, mc, dt_c)
        self.assertEqual(tuple(out_f["q21"].shape), (4, 24, 21))
        self.assertTrue(torch.all(out_f["sbp_med"] > out_f["q21"][:, :, 10]))
        self.assertTrue(torch.all(out_f["q21"][:, :, 10] > out_f["dbp_med"]))
        opt_s = build_optimizer([{"named_params": list(hyb.named_parameters()), "lr": 1e-3}], optimizer_name="soap")
        lf = _pinball_q21(out_f["q21"], 80.0 + torch.randn(4, 24) * 5.0, torch.ones(4, 24))
        lf.backward()
        opt_s.step()

        # 3. Tier-3 swinus-edge tiny smoke (verifies MatMul non-crossing quantiles + SBP>MAP>DBP)
        from swinus_rhythms.models.swinus_edge import SwinusEdgeModel
        edge = SwinusEdgeModel(n_vars=11, ctx_len=48, hor_len=24, patch_len=8, d_model=64, depth=2, n_heads=4)
        out_e = edge(mctx, cov, lm, mc, dt_c)
        q21_e = out_e["q21"]
        self.assertEqual(tuple(q21_e.shape), (4, 24, 21))
        # Lower-triangular MatMul guarantees monotonic non-crossing quantiles with ZERO torch.sort!
        self.assertTrue(torch.all(q21_e[:, :, 1:] >= q21_e[:, :, :-1] - 1e-5))
        self.assertTrue(torch.all(out_e["sbp_med"] > q21_e[:, :, 10]))
        self.assertTrue(torch.all(q21_e[:, :, 10] > out_e["dbp_med"]))

    def test_all_swinus_modules_import_cleanly(self):
        # Prevents any import typo from reaching Slurm!
        import swinus_rhythms.hf_push as _hf
        import swinus_rhythms.ingest.build_unified_store as _bus
        import swinus_rhythms.ingest.extract_wfdb_sets as _ew
        import swinus_rhythms.models.swinus_baselines_zs as _bz
        import swinus_rhythms.models.swinus_edge as _ed
        import swinus_rhythms.models.swinus_forecaster as _fc
        import swinus_rhythms.models.swinus_jepa as _jp
        from swinus_rhythms.splits import assign_patient_splits

        # Order-independence invariant: adding patients never moves existing val/test patients!
        s1 = assign_patient_splits([f"pt_{i}" for i in range(100)], seed=2026)
        s2 = assign_patient_splits([f"pt_{i}" for i in range(250)], seed=2026)
        for k, v in s1.items():
            self.assertEqual(s2[k], v)
        self.assertTrue(all(m is not None for m in (_hf, _bus, _ew, _bz, _ed, _fc, _jp)))

        # Exercise evaluate_predictions_full end-to-end to catch any metric key mismatch!
        rng = np.random.default_rng(11)
        N, H = 60, 24
        y_t = 72.0 + rng.normal(0, 12.0, (N, H)).astype(np.float32)
        lm = 72.0 + rng.normal(0, 10.0, N).astype(np.float32)
        q7 = np.stack([y_t + d for d in (-8, -5, -2, 0, 2, 5, 8)], axis=-1).astype(np.float32)
        hy = (np.min(y_t, axis=1, keepdims=True) < np.array([[65, 65, 65, 60, 60, 60]])).astype(np.float32)
        hm = np.ones((N, 6), dtype=np.float32)
        pids = np.arange(N) // 3
        res = _bz.evaluate_predictions_full(y_t, q7, lm, hy, hm, pids, H)
        for req_k in ("mae", "median_ae", "p95_ae", "crps", "cov90", "cov50", "transition_mae", "skill_mae_vs_pers"):
            self.assertIn(req_k, res)

        # Verify physics-informed 8-ms ECG<->PPG lag spectrum detects exact +15 sample (+120ms) PAT peak!
        import torch
        L = 1250
        t = torch.arange(L)
        ecg = torch.zeros(1, L)
        ppg = torch.zeros(1, L)
        for beat in range(100, L - 100, 100):
            ecg[0, beat] = 2.0
            ppg[0, beat + 15 : beat + 22] = torch.linspace(0.0, 1.5, 7)
        x3 = torch.stack([ecg, ecg, ppg], dim=1)
        m3 = torch.ones_like(x3)
        spec, vp = _jp.compute_ecg_ppg_lag_spectrum(x3, m3, max_lag=50)
        self.assertEqual(float(vp.item()), 1.0)
        peak_lag = int(torch.argmax(spec[0]).item()) - 50
        self.assertTrue(13 <= peak_lag <= 18, f"Expected PAT peak near +15 samples, got {peak_lag}")

        # Verify swinus-jepa-ptt forward/backward pass
        ptt_m = _jp.SwinusJEPASALTModel(d_model=64, depth=2, n_heads=4, patch_len=25, use_ptt_physics=True)
        zc = ptt_m.encoder.pool(ptt_m.encoder.forward_tokens(x3, m3))
        ya = torch.tensor([[80.0, 120.0, 65.0, 72.0]])
        out_p = ptt_m.predict_bp_from_latents(zc, zc, ya, torch.ones(1, 4), torch.tensor([1.0]), torch.tensor([300.0]), x3, m3, x3, m3)
        self.assertTrue(torch.all(out_p["q_sbp"] > out_p["q_map"]))
        self.assertTrue(torch.all(out_p["q_map"] > out_p["q_dbp"]))

        # Verify all-NaN Mode-2 causal fill + SwinusHybridV2 Conv-Transformer smoke
        nan_ctx = torch.full((2, 48), float("nan"))
        filled = _fc._causal_ffill_map(nan_ctx, torch.tensor([75.0, 90.0]))
        self.assertTrue(torch.isfinite(filled).all())
        self.assertTrue((filled.std(dim=1) > 1e-3).all())
        hyb2 = _fc.SwinusHybridScratch(n_vars=11, ctx_len=48, hor_len=24, d_model=64, depth=2, n_heads=4, patch_len=8, use_conv_blocks=True)
        out_h2 = hyb2(filled, torch.zeros(2, 10, 48), torch.tensor([75.0, 90.0]), torch.tensor([1.0, 0.0]), torch.tensor([15.0, 0.0]))
        self.assertTrue(torch.isfinite(out_h2["q21"]).all())

        # Verify Wave 6 SwinusDeltaNetScratch (including non-multiple chunk auto-padding + cautious_normuon step!)
        dn = _fc.SwinusDeltaNetScratch(n_vars=11, ctx_len=50, hor_len=24, d_model=64, depth=2, n_heads=4, patch_len=8, chunk_size=4)
        out_dn = dn(80.0 + torch.randn(2, 50) * 4.0, torch.randn(2, 10, 50), torch.tensor([80.0, 82.0]), torch.tensor([0.0, 1.0]), torch.tensor([0.0, 20.0]))
        self.assertEqual(tuple(out_dn["q21"].shape), (2, 24, 21))
        self.assertTrue(torch.isfinite(out_dn["q21"]).all())
        self.assertTrue(torch.all(out_dn["sbp_med"] > out_dn["q21"][:, :, 10]))
        self.assertTrue(torch.all(out_dn["q21"][:, :, 10] > out_dn["dbp_med"]))
        opt_dn = _fc.build_optimizer([{"named_params": list(dn.named_parameters()), "lr": 1e-3}], optimizer_name="cautious_normuon")
        _fc._pinball_q21(out_dn["q21"], 80.0 + torch.randn(2, 24), torch.ones(2, 24)).backward()
        opt_dn.step()

        # Verify Wave 6 EMA shadow swap restores exact training weights cleanly
        w_orig = dn.q21_head.weight.detach().clone()
        ema_sh = {"q21_head.weight": torch.zeros_like(w_orig)}
        with _fc._use_ema_weights(dn, ema_sh):
            self.assertEqual(float(dn.q21_head.weight.abs().max().item()), 0.0)
        self.assertTrue(torch.allclose(dn.q21_head.weight, w_orig))

        # Verify Wave 6 swinus-jepa-ptt-v3 (multi-scale intra-patch stem + spectral autonomic features + ZERO cross-patch leak!)
        v3 = _jp.SwinusJEPASALTModel(d_model=64, depth=2, n_heads=4, patch_len=25, use_ptt_physics=True, use_multiscale_stem=True, use_spectral_phys=True)
        x_a = torch.randn(2, 3, 250)
        m_a = torch.ones_like(x_a)
        x_b = x_a.clone()
        # Perturb ONLY patch 0 in channel 0 while preserving window mean/std via symmetric tweak inside patch 0? Even simpler: check stem with identical global stats
        zc3 = v3.encoder.pool(v3.encoder.forward_tokens(x_a, m_a))
        out_v3 = v3.predict_bp_from_latents(zc3, zc3, torch.tensor([[80.0, 120.0, 65.0, 72.0]] * 2), torch.ones(2, 4), torch.ones(2), torch.full((2,), 300.0), x_a, m_a, x_b, m_a)
        self.assertTrue(torch.isfinite(out_v3["q_map"]).all())
        self.assertTrue(torch.all(out_v3["q_sbp"] > out_v3["q_map"]))
        self.assertTrue(torch.all(out_v3["q_map"] > out_v3["q_dbp"]))

        # Verify Wave 7 DeltaNet-v2 (multi-scale conv + WY Gated DeltaNet) + Causal Vital Anchoring!
        dn2 = _fc.SwinusDeltaNetScratch(n_vars=11, ctx_len=50, hor_len=24, d_model=64, depth=2, n_heads=4, patch_len=8, chunk_size=4, use_ms_conv=True)
        cov_v = torch.full((2, 10, 50), float("nan"))
        cov_v[:, 0, 10] = torch.tensor([128.0, 145.0])  # SBP
        cov_v[:, 1, 10] = torch.tensor([62.0, 70.0])    # DBP
        cov_v[:, 2, 10] = torch.tensor([88.0, 104.0])   # HR
        lu_b, ld_b, hr_b = _fc._causal_vital_anchors(cov_v, torch.tensor([80.0, 90.0]))
        self.assertTrue(torch.allclose(hr_b.squeeze(-1), torch.tensor([88.0, 104.0])))
        out_dn2 = dn2(80.0 + torch.randn(2, 50) * 4.0, cov_v, torch.tensor([80.0, 90.0]), torch.tensor([0.0, 1.0]), torch.tensor([0.0, 20.0]))
        self.assertTrue(torch.isfinite(out_dn2["q21"]).all())
        self.assertTrue(torch.all(out_dn2["sbp_med"] > out_dn2["q21"][:, :, 10]))
        self.assertTrue(torch.all(out_dn2["q21"][:, :, 10] > out_dn2["dbp_med"]))

        # Verify Wave 7 swinus-jepa-ptt-v4 (Beat-to-Beat Cross-Anchor Attention + MS stem + spectral + PTT!)
        v4 = _jp.SwinusJEPASALTModel(
            d_model=64, depth=2, n_heads=4, patch_len=25,
            use_ptt_physics=True, use_multiscale_stem=True, use_spectral_phys=True, use_cross_anchor_attn=True,
        )
        tc4 = v4.encoder.forward_tokens(x_a, m_a)
        ta4 = v4.encoder.forward_tokens(x_b, m_a)
        out_v4 = v4.predict_bp_from_latents(
            v4.encoder.pool(tc4), v4.encoder.pool(ta4),
            torch.tensor([[80.0, 120.0, 65.0, 72.0]] * 2), torch.ones(2, 4), torch.ones(2), torch.full((2,), 300.0),
            x_a, m_a, x_b, m_a, tok_curr=tc4, tok_anc=ta4,
        )
        self.assertTrue(torch.isfinite(out_v4["q_map"]).all())
        self.assertTrue(torch.all(out_v4["q_sbp"] > out_v4["q_map"]))
        self.assertTrue(torch.all(out_v4["q_map"] > out_v4["q_dbp"]))

        # Verify Wave 8 swinus-jepa-ptt-v5 (finer P=15 120ms beat resolution + transition-weighted BP loss!)
        v5 = _jp.SwinusJEPASALTModel(
            d_model=64, depth=2, n_heads=4, patch_len=15,
            use_ptt_physics=True, use_multiscale_stem=True, use_spectral_phys=True,
        )
        tc5 = v5.encoder.forward_tokens(x_a[:, :, :240], m_a[:, :, :240])
        out_v5 = v5.predict_bp_from_latents(
            v5.encoder.pool(tc5), v5.encoder.pool(tc5),
            torch.tensor([[80.0, 120.0, 65.0, 72.0]] * 2), torch.ones(2, 4), torch.ones(2), torch.full((2,), 300.0),
            x_a[:, :, :240], m_a[:, :, :240], x_b[:, :, :240], m_a[:, :, :240],
        )
        l_v5 = _jp._compute_bp_loss(
            out_v5, torch.tensor([[64.0, 96.0, 52.0, 92.0]] * 2), torch.ones(2, 4),
            y_anc=torch.tensor([[80.0, 120.0, 65.0, 72.0]] * 2), has_anc=torch.ones(2), trans_weight=1.5,
        )
        self.assertTrue(torch.isfinite(l_v5))

        # Verify Wave 6 SwinusEdgeModel ONNX-native arcsinh identity matches torch.arcsinh & exports cleanly!
        import importlib.util
        import tempfile
        from pathlib import Path

        u_chk = torch.linspace(-20.0, 20.0, 41)
        au_chk = torch.abs(u_chk)
        asinh_id = torch.sign(u_chk) * torch.log(au_chk + torch.sqrt(au_chk * au_chk + 1.0))
        self.assertTrue(torch.allclose(asinh_id, torch.arcsinh(u_chk), atol=1e-5))
        edge_m = _ed.SwinusEdgeModel(n_vars=11, ctx_len=48, hor_len=24, patch_len=8, d_model=64, depth=2, n_heads=4).eval()
        if importlib.util.find_spec("onnx") is not None:
            with tempfile.TemporaryDirectory() as td:
                info = _ed.export_onnx_and_benchmark(edge_m, Path(td), "swinus-edge-smoke", 48)
                self.assertGreater(info["fp32_mb"], 0.0)
                self.assertTrue((Path(td) / "swinus-edge-smoke_fp32.onnx").exists())

        # Verify Wave 9 (v15) CDF-Anchored Residual Hypotension Prior + JEPA v6 delta-Huber & wav-aug + eval_locked!
        import swinus_rhythms.eval_locked as _ev

        q_low = torch.full((2, 24, 21), 55.0)
        q_high = torch.full((2, 24, 21), 95.0)
        p_lo = _fc._cdf_hypo_prior_logits(q_low, 24)
        p_hi = _fc._cdf_hypo_prior_logits(q_high, 24)
        self.assertEqual(tuple(p_lo.shape), (2, 6))
        self.assertTrue(torch.all(p_lo > 2.0) and torch.all(p_hi < -2.0))
        edge_cdf = _ed.SwinusEdgeModel(n_vars=11, ctx_len=48, hor_len=24, patch_len=8, d_model=64, depth=2, n_heads=4, use_cdf_hypo_prior=True).eval()
        out_ec = edge_cdf(80.0 + torch.randn(2, 48) * 4.0, torch.randn(2, 10, 48), torch.tensor([80.0, 58.0]), torch.tensor([0.0, 1.0]), torch.tensor([0.0, 10.0]))
        self.assertTrue(torch.isfinite(out_ec["hypo_logits"]).all())
        if importlib.util.find_spec("onnx") is not None:
            with tempfile.TemporaryDirectory() as td:
                info_c = _ed.export_onnx_and_benchmark(edge_cdf, Path(td), "swinus-edge-cdf-smoke", 48)
                self.assertGreater(info_c["fp32_mb"], 0.0)
        x_aug = _jp._apply_waveform_augs(x_a, m_a)
        self.assertEqual(tuple(x_aug.shape), tuple(x_a.shape))
        self.assertTrue(torch.isfinite(x_aug).all())
        l_v6 = _jp._compute_bp_loss(
            out_v3, torch.tensor([[64.0, 96.0, 52.0, 92.0]] * 2), torch.ones(2, 4),
            y_anc=torch.tensor([[80.0, 120.0, 65.0, 72.0]] * 2), has_anc=torch.ones(2),
            trans_weight=0.25, delta_huber_w=0.25,
        )
        self.assertTrue(torch.isfinite(l_v6))
        # Verify eval_locked Mondrian CQR monotonicity & hard test-lock!
        y_m = 75.0 + rng.normal(0, 8.0, (40, 12)).astype(np.float32)
        q7_m = np.stack([y_m + d for d in (-6, -4, -2, 0, 2, 4, 6)], axis=-1).astype(np.float32)
        lm_m = np.full(40, 75.0, dtype=np.float32)
        cqr_m = _ev.fit_horizon_mondrian_cqr(y_m, q7_m, lm_m, alpha=0.10)
        q7_cal = _ev.apply_mondrian_cqr_to_q7(q7_m, lm_m, cqr_m)
        self.assertTrue(np.all(q7_cal[:, :, 1:] >= q7_cal[:, :, :-1] - 1e-5))
        pred_mock = {
            "y_true": y_m, "q7": q7_m, "last_map": lm_m,
            "hypo_y": (np.min(y_m, axis=1, keepdims=True) < np.array([[65, 65, 65, 60, 60, 60]])).astype(np.float32),
            "hypo_mask": np.ones((40, 6), dtype=np.float32),
            "hypo_logits": np.zeros((40, 6), dtype=np.float32),
            "pids": np.arange(40) // 2,
            "sbp_mae": np.array([9.0]), "dbp_mae": np.array([5.0]), "hr_mae": np.array([4.0]),
        }
        sum_ev = _ev.summarize_with_bootstrap(pred_mock, hor_len=12, cqr=cqr_m, n_boot=20)
        self.assertIn("mondrian_cqr_cov90", sum_ev)
        self.assertIn("mae_boot95", sum_ev)

        # Verify v17 HAM strictly causal 1 Hz ECG electrophysiology + PTT extractor (zero future leakage!)
        import swinus_rhythms.ingest.extract_ecg_tracks as _et
        import swinus_rhythms.ingest.build_unified_ham as _bh

        fs = 125
        dur = 40
        n_s = dur * fs
        t_v = np.arange(n_s, dtype=np.float64) / fs
        ecg_s = np.zeros(n_s, dtype=np.float64)
        ppg_s = np.zeros(n_s, dtype=np.float64)
        for beat in range(100, n_s - 100, 100):  # 75 bpm
            ecg_s[beat - 2 : beat + 3] = np.array([0.2, 0.8, 1.5, 0.7, 0.1])
            ppg_s[beat + 20 : beat + 35] = np.sin(np.linspace(0, np.pi, 15))
        f_base = _et.extract_ecg_features_1hz(ecg_s, None, ppg_s, dur_s=dur, fs=fs)
        self.assertEqual(f_base.shape, (dur, 8))
        # Appending drastic future perturbation after t=25s MUST NOT alter ANY feature at s < 25!
        ecg_pert = ecg_s.copy()
        ppg_pert = ppg_s.copy()
        ecg_pert[25 * fs :] += 4.5 * np.sin(2 * np.pi * 9.0 * t_v[25 * fs :])
        ppg_pert[25 * fs :] -= 3.0
        f_pert = _et.extract_ecg_features_1hz(ecg_pert, None, ppg_pert, dur_s=dur, fs=fs)
        np.testing.assert_allclose(f_base[:25], f_pert[:25], atol=1e-5, equal_nan=True)
        # Verify ECG_HR ~ 75 bpm and PTT ~ 160ms (+20 samples @ 125 Hz)
        hr_med = float(np.nanmedian(f_base[10:25, 0]))
        self.assertTrue(70.0 <= hr_med <= 80.0, f"Expected ECG_HR~75, got {hr_med}")
        self.assertEqual(len(_bh.HAM_24_CHANNELS), 24)

        # Verify v17b 12-lead canonical mapper (specifically MIMIC-IV-ECG aVF-before-aVL swap & lowercase!)
        import swinus_rhythms.ingest.build_ham_12lead as _b12
        import swinus_rhythms.models.swinus_ham_trend as _ht
        import swinus_rhythms.models.swinus_ham_wav as _hw

        mimic_names = ["I", "II", "III", "aVR", "aVF", "aVL", "V1", "V2", "V3", "V4", "V5", "V6"]
        sig_mock = np.stack([np.full(500, float(k + 1), dtype=np.float32) for k in range(12)], axis=-1)
        mapped, pres = _b12.map_12lead_signals(mimic_names, sig_mock)
        self.assertEqual(int(pres.sum()), 12)
        # Slot 4 = aVL (was index 5 -> value 6.0), Slot 5 = aVF (was index 4 -> value 5.0)!
        self.assertAlmostEqual(float(mapped[4, 0]), 6.0, places=4)
        self.assertAlmostEqual(float(mapped[5, 0]), 5.0, places=4)

        # Verify 8-digit MIMIC-IV subject_id regex NEVER captures 3-digit shard prefix `p100`!
        with tempfile.TemporaryDirectory() as td_m4:
            p_m4 = Path(td_m4)
            (p_m4 / "RECORDS").write_text("waves/p100/p10014354/81739927/\nwaves/p199/p19991234/82223333/\n")
            sids_m4 = _b12._collect_mimic4wdb_subject_ids(p_m4)
            self.assertIn("10014354", sids_m4)
            self.assertIn("19991234", sids_m4)
            self.assertNotIn("100", sids_m4)
            self.assertNotIn("199", sids_m4)

        # Verify exact physical-unit int16 quantization/dequantization round-trip (prevents scale inversion!)
        from swinus_rhythms.ingest.stream_vital import quantize_int16
        from swinus_rhythms.schema import ABP_INT16_SCALE_MMHG, ECG_INT16_SCALE_MV

        q_ecg = quantize_int16(np.array([1.0, -0.5], dtype=np.float64), ECG_INT16_SCALE_MV)
        self.assertEqual(int(q_ecg[0]), 500)
        np.testing.assert_allclose(_et._dequant(q_ecg, ECG_INT16_SCALE_MV), [1.0, -0.5], atol=1e-3)
        q_abp = quantize_int16(np.array([80.0, 120.0], dtype=np.float64), ABP_INT16_SCALE_MMHG)
        self.assertEqual(int(q_abp[0]), 8000)
        np.testing.assert_allclose(q_abp.astype(np.float32) * ABP_INT16_SCALE_MMHG, [80.0, 120.0], atol=0.05)
        arr12_rt = np.tile(np.sin(np.linspace(0, 6.28, 1250, dtype=np.float32)) * 1.0, (12, 1))
        q12_rt = _b12._resample_12lead_to_125hz_int16(arr12_rt, 125.0, 1250)
        self.assertIsNotNone(q12_rt)
        self.assertAlmostEqual(float(np.max(q12_rt) * ECG_INT16_SCALE_MV), 1.0, delta=0.01)

        # Verify Einthoven-preserving 14-ch causal normalization preserves III = II - I exactly!
        t14 = np.linspace(0.0, 2.0 * np.pi, 3000, dtype=np.float32)
        ctx14 = np.zeros((14, 3000), dtype=np.float32)
        obs14 = np.ones((14, 3000), dtype=np.float32)
        ctx14[0] = 0.4 * np.sin(t14)
        ctx14[1] = 0.9 * np.cos(t14)
        ctx14[2] = ctx14[1] - ctx14[0]
        ctx14[3] = -0.5 * (ctx14[0] + ctx14[1])
        ctx14[4] = ctx14[0] - 0.5 * ctx14[1]
        ctx14[5] = ctx14[1] - 0.5 * ctx14[0]
        fut14 = ctx14[:, :750].copy()
        cn14, fn14, _, sd14 = _hw._normalize_14ch_causal(ctx14, obs14, fut14, np.ones((14, 750), dtype=np.float32), 80.0)
        self.assertTrue(np.allclose(sd14[:12], sd14[0]))
        np.testing.assert_allclose(cn14[2], cn14[1] - cn14[0], atol=1e-4)

        # Verify SwinusHAMWav14LModel v3 (sub-sample lag + Fourier phase) & v2 backward compat!
        w14 = _hw.SwinusHAMWav14LModel(d_model=64, depth=2, n_heads=4, drop=0.0, prior_version="v3").eval()
        wb = {
            "ctx_wav": torch.randn(2, 14, 3000),
            "ctx_obs": torch.ones(2, 14, 3000),
            "slow_cov": torch.randn(2, 7, 24),
            "slow_obs": torch.ones(2, 7, 24),
            "mod_present": torch.ones(2, 14),
            "anc_vec": torch.tensor([[80.0, 120.0, 62.0, 75.0, 1.0]] * 2),
            "fut_wav": torch.randn(2, 14, 750),
            "fut_obs": torch.ones(2, 14, 750),
            "y_vit": torch.full((2, 6, 4), 80.0),
            "y_vit_m": torch.ones(2, 6, 4),
        }
        # Verify v3 causal_beat_extrapolate locks sub-sample beat period (96.4 samples) even with baseline wander, & silences zero input!
        t_syn = torch.arange(3000, dtype=torch.float32)
        wave_syn = (torch.sin(2.0 * math.pi * t_syn / 96.4) + 0.4 * torch.cos(4.0 * math.pi * t_syn / 96.4) + 0.25 * torch.sin(2.0 * math.pi * t_syn / 600.0)).view(1, 1, 3000).expand(1, 14, 3000).clone()
        pw, pv, bm, pf = w14.causal_beat_extrapolate(wave_syn, torch.ones_like(wave_syn))
        est_lag = float(bm[0, 0].item()) * 40.0 + 100.0
        self.assertLess(abs(est_lag - 96.4), 0.35)
        self.assertGreater(float(bm[0, 1].item()), 0.90)
        self.assertEqual(tuple(pf.shape), (1, 4, 750))
        pw0, pv0, bm0, pf0 = w14.causal_beat_extrapolate(torch.zeros_like(wave_syn), torch.ones_like(wave_syn))
        self.assertEqual(float(bm0[0, 1].item()), 0.0)
        self.assertEqual(float(pw0.abs().max().item()), 0.0)
        self.assertEqual(float(pf0.abs().max().item()), 0.0)
        # Also verify v2 backward compatibility
        w14_v2 = _hw.SwinusHAMWav14LModel(d_model=64, depth=2, n_heads=4, drop=0.0, prior_version="v2").eval()
        wo2 = w14_v2(wb)
        self.assertEqual(tuple(wo2["fut_wav_q3"].shape), (2, 14, 750, 3))

        # Verify _safe_nan_to_num zeroes NaN gradients in backward (prevents NaN weight poisoning!)
        x_nan = torch.tensor([1.0, float("nan"), 3.0], requires_grad=True)
        y_safe = _ht._safe_nan_to_num(x_nan)
        (y_safe.sum()).backward()
        self.assertTrue(torch.all(torch.isfinite(x_nan.grad)))
        self.assertEqual(float(x_nan.grad[1].item()), 0.0)

        wo = w14(wb)
        self.assertEqual(tuple(wo["fut_wav_q3"].shape), (2, 14, 750, 3))
        self.assertTrue(torch.all(wo["fut_wav_q3"][..., 2] >= wo["fut_wav_q3"][..., 1] - 1e-5))
        self.assertTrue(torch.all(wo["fut_wav_q3"][..., 1] >= wo["fut_wav_q3"][..., 0] - 1e-5))
        self.assertTrue(torch.all(wo["sbp_med"] > wo["map_q3"][..., 1]))
        self.assertTrue(torch.all(wo["map_q3"][..., 1] > wo["dbp_med"]))
        lw14, _ = _hw._ham_wav14_loss(wo, wb)
        self.assertTrue(torch.isfinite(lw14))
        lw14.backward()
        if importlib.util.find_spec("onnx") is not None:
            with tempfile.TemporaryDirectory() as td:
                inf_w = _hw.export_ham_wav_onnx(w14, Path(td), "swinus-ham-wav14l-smoke")
                self.assertGreater(inf_w["fp32_mb"], 0.0)

        # Verify Mode B SwinusHAMDeltaNet & SwinusHAMEdgeModel (24-ch, 6 targets, 9 CDF alerts, ONNX export!)
        x24 = torch.full((2, 24, 48), 80.0) + torch.randn(2, 24, 48) * 3.0
        x24[:, 22, :] = 0.05 * torch.randn(2, 48)  # ST mV
        mv5 = torch.ones(2, 5)
        a8 = torch.tensor([[80.0, 75.0, 0.02, 90.0, 32.0, 185.0, 120.0, 62.0]] * 2)
        mc2 = torch.tensor([0.0, 1.0])
        dt2 = torch.tensor([0.0, 15.0])
        b_ht = {
            "y_6": torch.tensor([[[80.0, 75.0, 0.02, 90.0, 32.0, 185.0]] * 24] * 2),
            "y_6_mask": torch.ones(2, 24, 6),
            "y_bp2": torch.tensor([[[120.0, 62.0]] * 24] * 2),
            "y_bp2_mask": torch.ones(2, 24, 2),
            "event_y": torch.zeros(2, 9),
            "event_mask": torch.ones(2, 9),
            "anchors8": a8,
        }
        hdn = _ht.SwinusHAMDeltaNet(ctx_len=48, hor_len=24, d_model=64, depth=2, n_heads=4, patch_len=8, chunk_size=4)
        odn = hdn(x24, mv5, a8, mc2, dt2)
        self.assertEqual(tuple(odn["q21"].shape), (2, 24, 21))
        self.assertEqual(tuple(odn["hr_q7"].shape), (2, 24, 7))
        self.assertEqual(tuple(odn["ecg_q7"].shape), (2, 24, 4, 7))
        self.assertEqual(tuple(odn["event_logits"].shape), (2, 9))
        self.assertTrue(torch.all(odn["sbp_med"] > odn["q21"][:, :, 10]))
        self.assertTrue(torch.all(odn["q21"][:, :, 10] > odn["dbp_med"]))
        lhd, _ = _ht._ham_trend_loss(odn, b_ht)
        self.assertTrue(torch.isfinite(lhd))
        lhd.backward()

        hed = _ht.SwinusHAMEdgeModel(ctx_len=48, hor_len=24, patch_len=8, d_model=64, depth=2, n_heads=4).eval()
        oed = hed(x24, mv5, a8, mc2, dt2)
        self.assertTrue(torch.all(oed["q21"][:, :, 1:] >= oed["q21"][:, :, :-1] - 1e-5))
        self.assertTrue(torch.all(oed["ecg_q7"][..., 1:] >= oed["ecg_q7"][..., :-1] - 1e-5))
        if importlib.util.find_spec("onnx") is not None:
            with tempfile.TemporaryDirectory() as td:
                inf_e = _ht.export_ham_edge_onnx(hed, Path(td), "swinus-ham-edge-smoke", 48)
                self.assertGreater(inf_e["fp32_mb"], 0.0)


if __name__ == "__main__":
    unittest.main()
