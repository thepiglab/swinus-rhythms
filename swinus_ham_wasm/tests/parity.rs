//! Exact PyTorch-vs-Rust numerical parity tests for `swinus_ham_wasm`:
//!   1. `HamTrendModel` (`SWH2` = `SwinusHAMEdgeModel` 24-ch BP+HR+ECG + 9 CDF alerts)
//!   2. `HamWav14Model` (`SWW2` = `SwinusHAMWav14LModel` v2 14-ch 125 Hz 12-Lead ECG+PPG+ABP)

use std::fs;
use std::path::Path;
use swinus_ham_wasm::ham_trend::{HamTrendModel, N_HAM_CH};
use swinus_ham_wasm::ham_wav14l::{HamWav14Model, N_WAV_CH};

fn read_f32s(path: &Path) -> Vec<f32> {
    let raw = fs::read(path).unwrap_or_else(|e| panic!("missing fixture {}: {e}", path.display()));
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn parity_ham_trend_matches_pytorch() {
    let dir = Path::new("tests/refs");
    let bin_p = dir.join("ham_trend_ref.bin");
    if !bin_p.exists() {
        eprintln!("Skipping parity_ham_trend_matches_pytorch (run export_ham_wasm.py --smoke-refs-dir first)");
        return;
    }
    let m = HamTrendModel::from_bytes(&fs::read(&bin_p).unwrap()).unwrap();
    let inp = read_f32s(&dir.join("ham_trend_in.f32"));
    let exp = read_f32s(&dir.join("ham_trend_out.f32"));

    let l = m.cfg.ctx_len;
    let x24 = &inp[0..N_HAM_CH * l];
    let mut off = N_HAM_CH * l;
    let mv: [f32; 5] = inp[off..off + 5].try_into().unwrap();
    off += 5;
    let a8: [f32; 8] = inp[off..off + 8].try_into().unwrap();
    off += 8;
    let mc = inp[off];
    let dt = inp[off + 1];

    let o = m.forward(x24, &mv, &a8, mc, dt);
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
        "[PARITY HAM-Trend SWH2] len={} max_abs_diff={:.6} (at idx {}: got={} exp={})",
        got.len(), max_diff, worst_i, got[worst_i], exp[worst_i]
    );
    assert!(max_diff < 1e-3, "HAM-Trend parity drift too large: {max_diff}");
}

#[test]
fn parity_ham_wav14l_matches_pytorch() {
    let dir = Path::new("tests/refs");
    let bin_p = dir.join("ham_wav14l_ref.bin");
    if !bin_p.exists() {
        eprintln!("Skipping parity_ham_wav14l_matches_pytorch (run export_ham_wasm.py --smoke-refs-dir first)");
        return;
    }
    let m = HamWav14Model::from_bytes(&fs::read(&bin_p).unwrap()).unwrap();
    let inp = read_f32s(&dir.join("ham_wav14l_in.f32"));
    let exp = read_f32s(&dir.join("ham_wav14l_out.f32"));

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

    let o = m.forward(cw, co, sc, so, &mp, &av);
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
        "[PARITY HAM-Wav-14L SWW2] len={} max_abs_diff={:.6} (at idx {}: got={} exp={})",
        got.len(), max_diff, worst_i, got[worst_i], exp[worst_i]
    );
    assert!(max_diff < 1e-3, "HAM-Wav-14L parity drift too large: {max_diff}");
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

