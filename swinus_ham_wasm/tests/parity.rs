//! Exact PyTorch-vs-Rust numerical parity tests for `swinus_ham_wasm`:
//!   1. `HamTrendModel` (`SWH2` = `SwinusHAMEdgeModel` 24-ch BP+HR+ECG + 9 CDF alerts)
//!   2. `HamWav14Model` (`SWW2` = `SwinusHAMWav14LModel` v2 14-ch 125 Hz 12-Lead ECG+PPG+ABP)

use std::fs;
use std::path::Path;
use swinus_ham_wasm::ham_trend::{HamTrendModel, N_HAM_CH};
use swinus_ham_wasm::ham_v2::{HamV2Model, N_HAM44_CH};
use swinus_ham_wasm::ham_wav14l::{HamWav14Model, N_WAV_CH};

fn read_f32s(path: &Path) -> Vec<f32> {
    let raw = fs::read(path).unwrap_or_else(|e| panic!("missing fixture {}: {e}", path.display()));
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn verify_trend_fixture(bin_p: &Path, in_p: &Path, out_p: &Path, label: &str) {
    let t0 = std::time::Instant::now();
    let m = HamTrendModel::from_bytes(&fs::read(bin_p).unwrap()).unwrap();
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let inp = read_f32s(in_p);
    let exp = read_f32s(out_p);

    let l = m.cfg.ctx_len;
    let x24 = &inp[0..N_HAM_CH * l];
    let mut off = N_HAM_CH * l;
    let mv: [f32; 5] = inp[off..off + 5].try_into().unwrap();
    off += 5;
    let a8: [f32; 8] = inp[off..off + 8].try_into().unwrap();
    off += 8;
    let mc = inp[off];
    let dt = inp[off + 1];

    let t1 = std::time::Instant::now();
    let o = m.forward(x24, &mv, &a8, mc, dt);
    let run_ms = t1.elapsed().as_secs_f64() * 1e3;
    let mut got = Vec::new();
    got.extend_from_slice(&o.map_q21);
    got.extend_from_slice(&o.sbp_med);
    got.extend_from_slice(&o.dbp_med);
    got.extend_from_slice(&o.hr_q7);
    got.extend_from_slice(&o.ecg_q7);
    got.extend_from_slice(&o.event_logits);

    assert_eq!(got.len(), exp.len(), "output length mismatch");
    let mut max_diff = 0f32;
    let mut worst_i = 0usize;
    for (i, (&g, &e)) in got.iter().zip(&exp).enumerate() {
        assert!(g.is_finite(), "non-finite output at {i}");
        let d = (g - e).abs();
        if d > max_diff {
            max_diff = d;
            worst_i = i;
        }
    }
    println!(
        "[PARITY {label}] len={} max_abs_diff={:.6} (at idx {}: got={} exp={}) | load={:.1}ms infer={:.1}ms",
        got.len(), max_diff, worst_i, got[worst_i], exp[worst_i], load_ms, run_ms
    );
    assert!(max_diff < 5e-3, "{label} parity drift too large: {max_diff}");
}

#[test]
fn parity_ham_trend_matches_pytorch() {
    let dir = Path::new("tests/refs");
    let bin_p = dir.join("ham_trend_ref.bin");
    if bin_p.exists() {
        verify_trend_fixture(
            &bin_p,
            &dir.join("ham_trend_in.f32"),
            &dir.join("ham_trend_out.f32"),
            "HAM-Trend SWH2",
        );
    }
    if let Ok(ext_dir) = std::env::var("SWINUS_VERIFY_TREND_DIR") {
        let ed = Path::new(&ext_dir);
        let bin_name = std::env::var("SWINUS_VERIFY_TREND_BIN")
            .unwrap_or_else(|_| "swinus-ham-edge-14m-1m-v2.bin".to_string());
        let ref_sub = std::env::var("SWINUS_VERIFY_TREND_REF").unwrap_or_else(|_| "refs_trend".to_string());
        verify_trend_fixture(
            &ed.join(&bin_name),
            &ed.join(&ref_sub).join("ham_trend_in.f32"),
            &ed.join(&ref_sub).join("ham_trend_out.f32"),
            &format!("REAL TRAINED {bin_name}"),
        );
    }
}

fn verify_wav14l_fixture(bin_p: &Path, in_p: &Path, out_p: &Path, label: &str) {
    let t0 = std::time::Instant::now();
    let m = HamWav14Model::from_bytes(&fs::read(bin_p).unwrap()).unwrap();
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let inp = read_f32s(in_p);
    let exp = read_f32s(out_p);

    let ctx_n = m.cfg.ctx_n;
    let ctx_s = ctx_n / 125;
    let mut off = 0usize;
    let cw = &inp[off..off + N_WAV_CH * ctx_n];
    off += N_WAV_CH * ctx_n;
    let co = &inp[off..off + N_WAV_CH * ctx_n];
    off += N_WAV_CH * ctx_n;
    let sc = &inp[off..off + 7 * ctx_s];
    off += 7 * ctx_s;
    let so = &inp[off..off + 7 * ctx_s];
    off += 7 * ctx_s;
    let mp: [f32; N_WAV_CH] = inp[off..off + N_WAV_CH].try_into().unwrap();
    off += N_WAV_CH;
    let av: [f32; 5] = inp[off..off + 5].try_into().unwrap();

    let t1 = std::time::Instant::now();
    let o = m.forward(cw, co, sc, so, &mp, &av);
    let run_ms = t1.elapsed().as_secs_f64() * 1e3;
    let mut got = Vec::new();
    got.extend_from_slice(&o.fut_wav_q3);
    got.extend_from_slice(&o.map_q3);
    got.extend_from_slice(&o.sbp_med);
    got.extend_from_slice(&o.dbp_med);
    got.extend_from_slice(&o.hr_q3);

    assert_eq!(got.len(), exp.len(), "output length mismatch");
    let mut max_diff = 0f32;
    let mut worst_i = 0usize;
    for (i, (&g, &e)) in got.iter().zip(&exp).enumerate() {
        assert!(g.is_finite(), "non-finite output at {i}");
        let d = (g - e).abs();
        if d > max_diff {
            max_diff = d;
            worst_i = i;
        }
    }
    println!(
        "[PARITY {label}] len={} max_abs_diff={:.6} (at idx {}: got={} exp={}) | load={:.1}ms infer={:.1}ms",
        got.len(), max_diff, worst_i, got[worst_i], exp[worst_i], load_ms, run_ms
    );
    assert!(max_diff < 1e-3, "{label} parity drift too large: {max_diff}");
}

#[test]
fn parity_ham_wav14l_matches_pytorch() {
    let dir = Path::new("tests/refs");
    let bin_p = dir.join("ham_wav14l_ref.bin");
    if bin_p.exists() {
        verify_wav14l_fixture(
            &bin_p,
            &dir.join("ham_wav14l_in.f32"),
            &dir.join("ham_wav14l_out.f32"),
            "HAM-Wav-14L SWW2",
        );
    }
    let bin_v3 = dir.join("ham_wav14l_v3_ref.bin");
    if bin_v3.exists() {
        verify_wav14l_fixture(
            &bin_v3,
            &dir.join("ham_wav14l_v3_in.f32"),
            &dir.join("ham_wav14l_v3_out.f32"),
            "HAM-Wav-14L SWW3",
        );
    }
    if let Ok(ext_dir) = std::env::var("SWINUS_VERIFY_WAV14L_DIR") {
        let ed = Path::new(&ext_dir);
        let bin_name = std::env::var("SWINUS_VERIFY_WAV14L_BIN")
            .unwrap_or_else(|_| "swinus-ham-wav14l-14m-edge-v2.bin".to_string());
        verify_wav14l_fixture(
            &ed.join(bin_name),
            &ed.join("ham_wav14l_in.f32"),
            &ed.join("ham_wav14l_out.f32"),
            "REAL TRAINED HAM-Wav-14L",
        );
    }
}

#[test]
fn parity_ham_v2_matches_pytorch() {
    let verify_v2 = |bin_p: &Path, in_p: &Path, out_p: &Path, label: &str| {
        let t0 = std::time::Instant::now();
        let m = HamV2Model::from_bytes(&fs::read(bin_p).unwrap()).unwrap();
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        let inp = read_f32s(in_p);
        let exp = read_f32s(out_p);

        let l = m.cfg.ctx_len;
        let x44 = &inp[0..N_HAM44_CH * l];
        let mut off = N_HAM44_CH * l;
        let mv6: [f32; 6] = inp[off..off + 6].try_into().unwrap();
        off += 6;
        let a8: [f32; 8] = inp[off..off + 8].try_into().unwrap();
        off += 8;
        let mc = inp[off];
        let dt = inp[off + 1];

        let t1 = std::time::Instant::now();
        let o = m.forward(x44, &mv6, &a8, mc, dt);
        let run_ms = t1.elapsed().as_secs_f64() * 1e3;
        let mut got = Vec::new();
        got.extend_from_slice(&o.map_q21);
        got.extend_from_slice(&o.sbp_med);
        got.extend_from_slice(&o.dbp_med);
        got.extend_from_slice(&o.hr_q7);
        got.extend_from_slice(&o.ecg_q7);
        got.extend_from_slice(&o.event_logits);
        got.extend_from_slice(&o.hypo65_step_logits);
        got.extend_from_slice(&o.nadir_logits);
        got.extend_from_slice(&o.traj_k8);

        assert_eq!(got.len(), exp.len(), "HAM-v2 output length mismatch");
        let mut max_diff = 0f32;
        let mut worst_i = 0usize;
        for (i, (&g, &e)) in got.iter().zip(&exp).enumerate() {
            assert!(g.is_finite(), "non-finite HAM-v2 output at {i}");
            let d = (g - e).abs();
            if d > max_diff {
                max_diff = d;
                worst_i = i;
            }
        }
        println!(
            "[PARITY {label}] len={} max_abs_diff={:.6} (at idx {}: got={} exp={}) | load={:.1}ms infer={:.1}ms",
            got.len(), max_diff, worst_i, got[worst_i], exp[worst_i], load_ms, run_ms
        );
        assert!(max_diff < 5e-3, "{label} parity drift too large: {max_diff}");
    };

    let dir = Path::new("tests/refs");
    let bin_p = dir.join("ham_v2_ref.bin");
    if bin_p.exists() {
        verify_v2(
            &bin_p,
            &dir.join("ham_v2_in.f32"),
            &dir.join("ham_v2_out.f32"),
            "HAM-v2 SWH3",
        );
    }
    if let Ok(ext_dir) = std::env::var("SWINUS_VERIFY_V2_DIR") {
        let ed = Path::new(&ext_dir);
        let bin_name = std::env::var("SWINUS_VERIFY_V2_BIN")
            .unwrap_or_else(|_| "swinus-ham-v2-edge-14m-1m.bin".to_string());
        let ref_sub = std::env::var("SWINUS_VERIFY_V2_REF").unwrap_or_else(|_| "refs_v2".to_string());
        verify_v2(
            &ed.join(&bin_name),
            &ed.join(&ref_sub).join("ham_v2_in.f32"),
            &ed.join(&ref_sub).join("ham_v2_out.f32"),
            &format!("REAL TRAINED {bin_name}"),
        );
    }
}

#[test]
fn ops_asinh_and_fp16_invariants() {
    use swinus_ham_wasm::ops::{asinh_onnx, half_to_f32, sigmoid, softplus};
    for u in [-25.0f32, -2.5, -0.1, 0.0, 0.1, 2.5, 25.0] {
        assert!((asinh_onnx(u) - u.asinh()).abs() < 1e-5, "asinh mismatch at {u}");
    }
    assert!((half_to_f32(0x3c00) - 1.0).abs() < 1e-6);
    assert!((half_to_f32(0xbc00) + 1.0).abs() < 1e-6);
    assert!((half_to_f32(0x0000)).abs() < 1e-9);
    assert!(softplus(-10.0) > 0.0 && softplus(30.0) == 30.0);
    assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
}

