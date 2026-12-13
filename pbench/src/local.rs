//! Single-process local FFT and `local_transpose` verification, timing, and gate metrics.

use std::f64::consts::{PI, TAU};
use std::sync::Arc;
use std::time::{Duration, Instant};

use mpi::topology::{Communicator, SimpleCommunicator};
use num_complex::Complex;
use pencil_array::{
    AxisPermutation, ExtraShape, LocalTransposePlan, MpiTopology, Pencil, PencilArray,
};
#[cfg(not(measured_tenferro))]
use pencil_fft::LocalC2cNdPlan;
use pencil_fft::{FftReal, R2rKind, R2rScalar};
#[cfg(not(measured_e2))]
use pencil_fft::{LocalC2cPlan, LocalDhtPlan, LocalR2cPlan, LocalR2rPlan, PlanOptions};

use crate::alloc_counter;
use crate::{BenchScalar, CellOutcome, CpuEnginePeakWindows, GateMetrics, Mode, ShapeSpec};

#[cfg(measured_e2)]
mod tenferro_1d;

#[cfg(not(measured_e2))]
use pencil_fft::R2rScalar as LineScalar;
#[cfg(measured_e2)]
use tenferro_1d::{eval_c2c_1d, eval_dht_1d, eval_r2c_1d, eval_r2r_1d};
#[cfg(measured_e2)]
use tenferro_tensor::TensorScalar as LineScalar;

#[cfg(measured_e2)]
use crate::distributed::fftw_available;
#[cfg(not(measured_e2))]
pub fn fftw_available() -> bool {
    LocalC2cPlan::<f32>::new_fftw(4, PlanOptions::default()).is_ok()
        && LocalC2cPlan::<f64>::new_fftw(4, PlanOptions::default()).is_ok()
}

pub fn run_local_cell<R>(
    world: Option<&SimpleCommunicator>,
    family: &str,
    row: &str,
    shape: ShapeSpec,
    batch: usize,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + R2rScalar<Real = R> + NdC2cScalar + LineScalar,
    Complex<R>: LineScalar,
{
    let use_fftw = match row {
        "rustfft" => false,
        "fftw" => true,
        other => return Err(format!("unknown engine row {other:?}")),
    };

    if use_fftw && (family == "c2c_nd_inplace" || family == "local_transpose") {
        let reason = if family == "c2c_nd_inplace" {
            "c2c_nd_inplace is measured on the CPU row only"
        } else {
            "array transpose is backend-independent"
        };
        return Ok(CellOutcome::Skipped(reason.to_string()));
    }
    if use_fftw && !fftw_available() {
        return Ok(CellOutcome::Skipped("fftw runtime unavailable".to_string()));
    }

    match family {
        "c2c_1d" => eval_c2c_1d::<R>(shape.d0, batch, use_fftw, mode),
        "r2c_1d" => eval_r2c_1d::<R>(shape.d0, batch, use_fftw, false, mode),
        "c2r_1d" => eval_r2c_1d::<R>(shape.d0, batch, use_fftw, true, mode),
        "r2r_dct1" => eval_r2r_1d::<R>(shape.d0, batch, R2rKind::DctI, use_fftw, mode),
        "r2r_dct2" => eval_r2r_1d::<R>(shape.d0, batch, R2rKind::DctII, use_fftw, mode),
        "r2r_dct3" => eval_r2r_1d::<R>(shape.d0, batch, R2rKind::DctIII, use_fftw, mode),
        "r2r_dct4" => eval_r2r_1d::<R>(shape.d0, batch, R2rKind::DctIV, use_fftw, mode),
        "r2r_dst1" => eval_r2r_1d::<R>(shape.d0, batch, R2rKind::DstI, use_fftw, mode),
        "r2r_dst2" => eval_r2r_1d::<R>(shape.d0, batch, R2rKind::DstII, use_fftw, mode),
        "r2r_dst3" => eval_r2r_1d::<R>(shape.d0, batch, R2rKind::DstIII, use_fftw, mode),
        "r2r_dst4" => eval_r2r_1d::<R>(shape.d0, batch, R2rKind::DstIV, use_fftw, mode),
        "dht_1d" => eval_dht_1d::<R>(shape.d0, batch, use_fftw, mode),
        "c2c_nd_inplace" => eval_c2c_nd_inplace::<R>(shape.dims3()?, batch, mode),
        "local_transpose" => {
            let w = world.ok_or("MPI world required for local_transpose")?;
            eval_local_transpose_3d::<R>(w, shape.dims3()?, batch, mode)
        }
        other => Err(format!("unknown local family {other:?}")),
    }
}

fn measure_local<P>(
    mode: Mode,
    build_fwd: impl Fn() -> Result<P, String>,
    build_inv: impl Fn() -> Result<P, String>,
    step_fwd: impl FnMut(&mut P) -> Result<(), String>,
    verify_fwd: impl FnOnce(&P) -> Result<(), String>,
    step_inv: impl FnMut(&mut P) -> Result<(), String>,
    verify_roundtrip: impl FnOnce(&P) -> Result<(), String>,
) -> Result<CellOutcome, String> {
    measure_local_impl(
        (mode, true),
        |_| build_fwd(),
        |_| build_inv(),
        step_fwd,
        verify_fwd,
        step_inv,
        verify_roundtrip,
    )
}

const T0_BASELINE_REV: &str = "26c11b0275b19c76314bd4e845537907de28d997";

fn is_t0_library_rev() -> bool {
    option_env!("PBENCH_PENCIL_REV") == Some(T0_BASELINE_REV)
}

fn measure_local_nd<P>(
    mode: Mode,
    build_fwd: impl Fn(Option<&mut alloc_counter::PeakWindow>) -> Result<P, String>,
    build_inv: impl Fn(Option<&mut alloc_counter::PeakWindow>) -> Result<P, String>,
    step_fwd: impl FnMut(&mut P) -> Result<(), String>,
    verify_fwd: impl FnOnce(&P) -> Result<(), String>,
    step_inv: impl FnMut(&mut P) -> Result<(), String>,
    verify_roundtrip: impl FnOnce(&P) -> Result<(), String>,
) -> Result<CellOutcome, String> {
    measure_local_impl(
        (mode, is_t0_library_rev()),
        build_fwd,
        build_inv,
        step_fwd,
        verify_fwd,
        step_inv,
        verify_roundtrip,
    )
}

fn measure_local_impl<P>(
    (mode, require_zero_steady_in_verify): (Mode, bool),
    build_fwd: impl Fn(Option<&mut alloc_counter::PeakWindow>) -> Result<P, String>,
    build_inv: impl Fn(Option<&mut alloc_counter::PeakWindow>) -> Result<P, String>,
    mut step_fwd: impl FnMut(&mut P) -> Result<(), String>,
    verify_fwd: impl FnOnce(&P) -> Result<(), String>,
    mut step_inv: impl FnMut(&mut P) -> Result<(), String>,
    verify_roundtrip: impl FnOnce(&P) -> Result<(), String>,
) -> Result<CellOutcome, String> {
    match mode {
        Mode::Gates => {
            let mut win1 = alloc_counter::PeakWindow::start();
            let t_plan = Instant::now();
            let mut st_fwd = build_fwd(Some(&mut win1))?;
            let plan_ms = t_plan.elapsed().as_secs_f64() * 1e3;

            let pre_f1 = alloc_counter::snapshot();
            let t_first = Instant::now();
            step_fwd(&mut st_fwd)?;
            let first_exec_ms = t_first.elapsed().as_secs_f64() * 1e3;
            let post_f1 = alloc_counter::snapshot();

            let pre_pfi1 = alloc_counter::snapshot();
            step_inv(&mut st_fwd)?;
            let post_pfi1 = alloc_counter::snapshot();

            let pre_f2 = alloc_counter::snapshot();
            step_fwd(&mut st_fwd)?;
            let post_f2 = alloc_counter::snapshot();

            let pre_i2_w1 = alloc_counter::snapshot();
            step_inv(&mut st_fwd)?;
            let post_win1 = alloc_counter::snapshot();

            let peak_win1 = win1.finish(post_win1);
            verify_roundtrip(&st_fwd)?;
            drop(st_fwd);

            let mut win2 = alloc_counter::PeakWindow::start();
            let mut st_inv = build_inv(Some(&mut win2))?;
            let pre_i1 = alloc_counter::snapshot();
            step_inv(&mut st_inv)?;
            let post_i1 = alloc_counter::snapshot();

            let pre_pif1 = alloc_counter::snapshot();
            step_fwd(&mut st_inv)?;
            let post_pif1 = alloc_counter::snapshot();

            let pre_i2 = alloc_counter::snapshot();
            step_inv(&mut st_inv)?;
            let post_i2 = alloc_counter::snapshot();

            let pre_pif2 = alloc_counter::snapshot();
            step_fwd(&mut st_inv)?;
            let post_pif2 = alloc_counter::snapshot();
            let peak_win2 = win2.finish(post_pif2);
            drop(st_inv);

            let f1 = post_f1.alloc_calls.saturating_sub(pre_f1.alloc_calls);
            let f2 = post_f2.alloc_calls.saturating_sub(pre_f2.alloc_calls);
            let pfi1 = post_pfi1.alloc_calls.saturating_sub(pre_pfi1.alloc_calls);
            let pfi2 = post_win1.alloc_calls.saturating_sub(pre_i2_w1.alloc_calls);
            let i1 = post_i1.alloc_calls.saturating_sub(pre_i1.alloc_calls);
            let pif1 = post_pif1.alloc_calls.saturating_sub(pre_pif1.alloc_calls);
            let i2 = post_i2.alloc_calls.saturating_sub(pre_i2.alloc_calls);
            let pif2 = post_pif2.alloc_calls.saturating_sub(pre_pif2.alloc_calls);
            let fb1 = post_f1.alloc_bytes.saturating_sub(pre_f1.alloc_bytes);
            let fb2 = post_f2.alloc_bytes.saturating_sub(pre_f2.alloc_bytes);
            let pfib1 = post_pfi1.alloc_bytes.saturating_sub(pre_pfi1.alloc_bytes);
            let pfib2 = post_win1.alloc_bytes.saturating_sub(pre_i2_w1.alloc_bytes);
            let ib1 = post_i1.alloc_bytes.saturating_sub(pre_i1.alloc_bytes);
            let pifb1 = post_pif1.alloc_bytes.saturating_sub(pre_pif1.alloc_bytes);
            let ib2 = post_i2.alloc_bytes.saturating_sub(pre_i2.alloc_bytes);
            let pifb2 = post_pif2.alloc_bytes.saturating_sub(pre_pif2.alloc_bytes);

            Ok(CellOutcome::Gates(Box::new(GateMetrics {
                plan_ms,
                first_exec_ms,
                fwd_first_by_rank: vec![f1],
                fwd_steady_by_rank: vec![f2],
                post_fwd_inv_first_by_rank: vec![pfi1],
                post_fwd_inv_steady_by_rank: vec![pfi2],
                inv_first_independent: true,
                inv_first_by_rank: Some(vec![i1]),
                post_inv_fwd_first_by_rank: Some(vec![pif1]),
                inv_steady_by_rank: vec![i2],
                post_inv_fwd_steady_by_rank: Some(vec![pif2]),
                fwd_first_bytes_by_rank: vec![fb1],
                fwd_steady_bytes_by_rank: vec![fb2],
                post_fwd_inv_first_bytes_by_rank: vec![pfib1],
                post_fwd_inv_steady_bytes_by_rank: vec![pfib2],
                inv_first_bytes_by_rank: Some(vec![ib1]),
                post_inv_fwd_first_bytes_by_rank: Some(vec![pifb1]),
                inv_steady_bytes_by_rank: vec![ib2],
                post_inv_fwd_steady_bytes_by_rank: Some(vec![pifb2]),
                transport_fwd_by_rank: vec![0],
                transport_inv_by_rank: vec![0],
                max_rank_peak_live_bytes: peak_win1.0.max(peak_win2.0),
                cpu_engine_peak_windows: match (peak_win1.1, peak_win2.1) {
                    (Some(a), Some(b)) => Some(CpuEnginePeakWindows {
                        forward_first: vec![a],
                        inverse_first: Some(vec![b]),
                    }),
                    (None, None) => None,
                    _ => {
                        return Err("only one local gate window built a CpuEngine".to_string());
                    }
                },
            })))
        }
        Mode::Verify => {
            let mut st = build_fwd(None)?;
            step_fwd(&mut st)?;
            verify_fwd(&st)?;
            step_inv(&mut st)?;

            let before = alloc_counter::snapshot();
            step_fwd(&mut st)?;
            step_inv(&mut st)?;
            let after = alloc_counter::snapshot();
            let allocs = after.alloc_calls.saturating_sub(before.alloc_calls);
            let alloc_bytes = after.alloc_bytes.saturating_sub(before.alloc_bytes);
            verify_roundtrip(&st)?;
            drop(st);

            let mut st_inv = build_inv(None)?;
            step_inv(&mut st_inv)?;
            step_fwd(&mut st_inv)?;
            let before_inv = alloc_counter::snapshot();
            step_inv(&mut st_inv)?;
            step_fwd(&mut st_inv)?;
            let after_inv = alloc_counter::snapshot();
            let inv_allocs = after_inv.alloc_calls.saturating_sub(before_inv.alloc_calls);
            let inv_alloc_bytes = after_inv.alloc_bytes.saturating_sub(before_inv.alloc_bytes);
            drop(st_inv);

            if require_zero_steady_in_verify
                && (allocs != 0 || alloc_bytes != 0 || inv_allocs != 0 || inv_alloc_bytes != 0)
            {
                return Err(format!(
                    "expected 0 steady-state Rust heap allocations, observed fwd-first={allocs} ({alloc_bytes} B), inv-first={inv_allocs} ({inv_alloc_bytes} B)"
                ));
            }
            Ok(CellOutcome::Verified {
                steady_allocs: Some(allocs),
                steady_alloc_bytes: Some(alloc_bytes),
                inv_steady_allocs: Some(inv_allocs),
                inv_steady_alloc_bytes: Some(inv_alloc_bytes),
            })
        }
        Mode::Run { prime_ms, reps } => {
            let mut st = build_fwd(None)?;
            let prime_dur = Duration::from_millis(prime_ms);
            let prime_start = Instant::now();
            loop {
                step_fwd(&mut st)?;
                step_inv(&mut st)?;
                if prime_start.elapsed() >= prime_dur {
                    break;
                }
            }
            let mut samples = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t0 = Instant::now();
                step_fwd(&mut st)?;
                step_inv(&mut st)?;
                samples.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            Ok(CellOutcome::Timed(samples))
        }
    }
}

fn check_1d_fourier_mode<R: BenchScalar>(
    label: &str,
    len: usize,
    got: Complex<R>,
    input_at: impl Fn(usize) -> (f64, f64),
) -> Result<(), String> {
    let k = usize::from(len > 1);
    let mut want_re = 0.0_f64;
    let mut want_im = 0.0_f64;
    for j in 0..len {
        let (xr, xi) = input_at(j);
        let theta = TAU * (j as f64) * (k as f64) / (len as f64);
        let (c, s) = (theta.cos(), -theta.sin());
        want_re += xr * c - xi * s;
        want_im += xr * s + xi * c;
    }
    let (gr, gi) = (R::to_f64(got.re), R::to_f64(got.im));
    if !gr.is_finite() || !gi.is_finite() {
        return Err(format!("MISMATCH {label} mode {k}: non-finite spectrum"));
    }
    let tol = R::tol() * (1.0 + len as f64) * (1.0 + want_re.abs() + want_im.abs());
    if (gr - want_re).abs() > tol || (gi - want_im).abs() > tol {
        return Err(format!(
            "MISMATCH {label} mode {k}: got ({gr}, {gi}), want ({want_re}, {want_im})"
        ));
    }
    Ok(())
}

fn check_c2c_1d_mode<R: BenchScalar>(len: usize, spectrum: &[Complex<R>]) -> Result<(), String> {
    let k = usize::from(len > 1);
    check_1d_fourier_mode("c2c_1d", len, spectrum[k], |j| {
        let v = R::sample_complex(j);
        (R::to_f64(v.re), R::to_f64(v.im))
    })
}

fn check_r2c_1d_mode<R: BenchScalar>(
    real_len: usize,
    spectrum: &[Complex<R>],
) -> Result<(), String> {
    let k = usize::from(real_len > 1);
    check_1d_fourier_mode("r2c_1d", real_len, spectrum[k], |j| {
        (R::to_f64(R::sample_real(j)), 0.0)
    })
}

#[cfg(not(measured_e2))]
fn eval_c2c_1d<R: BenchScalar + FftReal>(
    len: usize,
    batch: usize,
    use_fftw: bool,
    mode: Mode,
) -> Result<CellOutcome, String> {
    let total = len.checked_mul(batch).ok_or("size overflow")?;
    struct State<R: FftReal> {
        plan: LocalC2cPlan<R>,
        src: Vec<Complex<R>>,
        mid: Vec<Complex<R>>,
        dst: Vec<Complex<R>>,
        scratch: Vec<Complex<R>>,
    }
    let build = |seed_mid: bool| -> Result<State<R>, String> {
        let plan = if use_fftw {
            LocalC2cPlan::<R>::new_fftw(len, PlanOptions::default()).map_err(|e| e.to_string())?
        } else {
            LocalC2cPlan::<R>::new(len).map_err(|e| e.to_string())?
        };
        let scratch = vec![R::zero_c(); plan.scratch_len()];
        let mut src = vec![R::zero_c(); total];
        let mut mid = vec![R::zero_c(); total];
        if seed_mid {
            for (i, slot) in mid.iter_mut().enumerate() {
                *slot = R::sample_complex(i);
            }
        } else {
            for (i, slot) in src.iter_mut().enumerate() {
                *slot = R::sample_complex(i);
            }
        }
        Ok(State {
            plan,
            src,
            mid,
            dst: vec![R::zero_c(); total],
            scratch,
        })
    };

    measure_local(
        mode,
        || build(false),
        || build(true),
        |s| {
            s.plan
                .forward(&s.src, &mut s.mid, &mut s.scratch)
                .map_err(|e| e.to_string())
        },
        |s| check_c2c_1d_mode::<R>(len, &s.mid),
        |s| {
            s.plan
                .inverse(&s.mid, &mut s.dst, &mut s.scratch)
                .map_err(|e| e.to_string())
        },
        |s| R::check_complex_fn("c2c_1d", &s.dst, total, R::sample_complex, len),
    )
}

fn analytic_c2r_1d_spec<R: BenchScalar>(real_len: usize, batch_idx: usize, k: usize) -> Complex<R> {
    let sb = 1.0 + 0.125 * ((batch_idx % 8) as f64);
    if k == 0 {
        Complex::new(R::from_f64(1.25 * sb), R::zero_r())
    } else if real_len == 2 && k == 1 {
        Complex::new(R::from_f64(-0.5 * sb), R::zero_r())
    } else if real_len >= 3 && k == 1 {
        Complex::new(R::from_f64(0.375 * sb), R::from_f64(-0.625 * sb))
    } else if real_len >= 4 && real_len.is_multiple_of(2) && k == real_len / 2 {
        Complex::new(R::from_f64(-0.25 * sb), R::zero_r())
    } else {
        R::zero_c()
    }
}

fn analytic_c2r_1d_inverse_real<R: BenchScalar>(real_len: usize, batch_idx: usize, j: usize) -> R {
    let sb = 1.0 + 0.125 * ((batch_idx % 8) as f64);
    let mut y = 1.25 * sb;
    let alt = if j.is_multiple_of(2) { 1.0 } else { -1.0 };
    if real_len == 2 {
        y += (-0.5 * sb) * alt;
    } else if real_len >= 3 {
        let theta = TAU * (j as f64) / (real_len as f64);
        y += 2.0 * sb * (0.375 * theta.cos() + 0.625 * theta.sin());
        if real_len >= 4 && real_len.is_multiple_of(2) {
            y += (-0.25 * sb) * alt;
        }
    }
    R::from_f64(y / (real_len as f64))
}

fn fill_analytic_c2r_1d_spec<R: BenchScalar>(
    spec: &mut [Complex<R>],
    real_len: usize,
    batch: usize,
) {
    let complex_len = real_len / 2 + 1;
    for b in 0..batch {
        for k in 0..complex_len {
            spec[b * complex_len + k] = analytic_c2r_1d_spec(real_len, b, k);
        }
    }
}

#[cfg(not(measured_e2))]
fn eval_r2c_1d<R: BenchScalar + FftReal>(
    real_len: usize,
    batch: usize,
    use_fftw: bool,
    c2r_primary: bool,
    mode: Mode,
) -> Result<CellOutcome, String> {
    let real_total = real_len.checked_mul(batch).ok_or("size overflow")?;
    let complex_len = real_len / 2 + 1;
    let spec_total = complex_len.checked_mul(batch).ok_or("size overflow")?;
    let make_plan = || -> Result<LocalR2cPlan<R>, String> {
        if use_fftw {
            LocalR2cPlan::<R>::new_fftw(real_len, PlanOptions::default()).map_err(|e| e.to_string())
        } else {
            LocalR2cPlan::<R>::new(real_len).map_err(|e| e.to_string())
        }
    };

    let fill_analytic_spec =
        |spec: &mut [Complex<R>]| fill_analytic_c2r_1d_spec::<R>(spec, real_len, batch);

    struct State<R: FftReal> {
        plan: LocalR2cPlan<R>,
        src: Vec<R>,
        spec: Vec<Complex<R>>,
        dst: Vec<R>,
        real_line: Vec<R>,
        complex_line: Vec<Complex<R>>,
        scratch: Vec<Complex<R>>,
    }

    if c2r_primary {
        let build_c2r = |seed_real_for_inv: bool| -> Result<State<R>, String> {
            let plan = make_plan()?;
            let mut spec = vec![R::zero_c(); spec_total];
            let mut dst = vec![R::zero_r(); real_total];
            fill_analytic_spec(&mut spec);
            if seed_real_for_inv {
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = R::sample_real(i);
                }
            }
            Ok(State {
                real_line: vec![R::zero_r(); plan.real_len()],
                complex_line: vec![R::zero_c(); plan.complex_len()],
                scratch: vec![R::zero_c(); plan.scratch_len()],
                plan,
                src: Vec::new(),
                spec,
                dst,
            })
        };
        measure_local(
            mode,
            || build_c2r(false),
            || build_c2r(true),
            |s| {
                s.plan
                    .inverse(&s.spec, &mut s.dst, &mut s.complex_line, &mut s.scratch)
                    .map_err(|e| e.to_string())
            },
            |s| {
                R::check_real_fn(
                    "c2r_1d_fwd_oracle",
                    &s.dst,
                    real_total,
                    |idx| analytic_c2r_1d_inverse_real(real_len, idx / real_len, idx % real_len),
                    real_len,
                )
            },
            |s| {
                s.plan
                    .forward(&s.dst, &mut s.spec, &mut s.real_line, &mut s.scratch)
                    .map_err(|e| e.to_string())
            },
            |s| {
                R::check_complex_fn(
                    "c2r_1d_roundtrip",
                    &s.spec,
                    spec_total,
                    |idx| analytic_c2r_1d_spec(real_len, idx / complex_len, idx % complex_len),
                    real_len,
                )
            },
        )
    } else {
        let build_r2c = |seed_spec_for_inv: bool| -> Result<State<R>, String> {
            let plan = make_plan()?;
            let mut src = vec![R::zero_r(); real_total];
            let mut spec = vec![R::zero_c(); spec_total];
            for (i, slot) in src.iter_mut().enumerate() {
                *slot = R::sample_real(i);
            }
            if seed_spec_for_inv {
                fill_analytic_spec(&mut spec);
            }
            Ok(State {
                real_line: vec![R::zero_r(); plan.real_len()],
                complex_line: vec![R::zero_c(); plan.complex_len()],
                scratch: vec![R::zero_c(); plan.scratch_len()],
                plan,
                src,
                spec,
                dst: vec![R::zero_r(); real_total],
            })
        };
        measure_local(
            mode,
            || build_r2c(false),
            || build_r2c(true),
            |s| {
                s.plan
                    .forward(&s.src, &mut s.spec, &mut s.real_line, &mut s.scratch)
                    .map_err(|e| e.to_string())
            },
            |s| check_r2c_1d_mode::<R>(real_len, &s.spec),
            |s| {
                s.plan
                    .inverse(&s.spec, &mut s.dst, &mut s.complex_line, &mut s.scratch)
                    .map_err(|e| e.to_string())
            },
            |s| R::check_real_fn("r2c_1d", &s.dst, real_total, R::sample_real, real_len),
        )
    }
}

fn r2r_coeff(kind: R2rKind, n: usize, k: usize, j: usize) -> f64 {
    match kind {
        R2rKind::DctI => {
            if j == 0 || j == n - 1 {
                if j == n - 1 && k % 2 == 1 { -1.0 } else { 1.0 }
            } else {
                2.0 * (PI * (j as f64) * (k as f64) / ((n - 1) as f64)).cos()
            }
        }
        R2rKind::DctII => 2.0 * (PI * ((j as f64) + 0.5) * (k as f64) / (n as f64)).cos(),
        R2rKind::DctIII => {
            if j == 0 {
                1.0
            } else {
                2.0 * (PI * (j as f64) * ((k as f64) + 0.5) / (n as f64)).cos()
            }
        }
        R2rKind::DctIV => 2.0 * (PI * ((j as f64) + 0.5) * ((k as f64) + 0.5) / (n as f64)).cos(),
        R2rKind::DstI => {
            2.0 * (PI * ((j as f64) + 1.0) * ((k as f64) + 1.0) / ((n + 1) as f64)).sin()
        }
        R2rKind::DstII => 2.0 * (PI * ((j as f64) + 0.5) * ((k as f64) + 1.0) / (n as f64)).sin(),
        R2rKind::DstIII => {
            if j == n - 1 {
                if k.is_multiple_of(2) { 1.0 } else { -1.0 }
            } else {
                2.0 * (PI * ((j as f64) + 1.0) * ((k as f64) + 0.5) / (n as f64)).sin()
            }
        }
        R2rKind::DstIV => 2.0 * (PI * ((j as f64) + 0.5) * ((k as f64) + 0.5) / (n as f64)).sin(),
    }
}

fn check_r2r_1d_mode<R: BenchScalar + R2rScalar<Real = R>>(
    len: usize,
    kind: R2rKind,
    line: &[R],
) -> Result<(), String> {
    let k = usize::from(len > 1);
    let want: f64 = (0..len)
        .map(|j| R::to_f64(R::sample_real(j)) * r2r_coeff(kind, len, k, j))
        .sum();
    let got = R::to_f64(line[k]);
    let tol = R::tol() * (1.0 + len as f64) * (1.0 + want.abs());
    if !got.is_finite() || (got - want).abs() > tol {
        return Err(format!(
            "MISMATCH r2r_1d {kind:?} mode {k}: got {got}, want {want}"
        ));
    }
    Ok(())
}

#[cfg(not(measured_e2))]
fn eval_r2r_1d<R>(
    len: usize,
    batch: usize,
    kind: R2rKind,
    use_fftw: bool,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + R2rScalar<Real = R>,
{
    let total = len.checked_mul(batch).ok_or("size overflow")?;
    struct State<R: FftReal + R2rScalar<Real = R>> {
        plan: LocalR2rPlan<R>,
        src: Vec<R>,
        mid: Vec<R>,
        dst: Vec<R>,
        emb: Vec<Complex<R>>,
        scratch: Vec<Complex<R>>,
    }
    let build = |seed_mid: bool| -> Result<State<R>, String> {
        let plan = if use_fftw {
            LocalR2rPlan::<R>::new_fftw(len, kind, PlanOptions::default())
                .map_err(|e| e.to_string())?
        } else {
            LocalR2rPlan::<R>::new(len, kind).map_err(|e| e.to_string())?
        };
        let emb = vec![R::zero_c(); plan.embedding_len()];
        let scratch = vec![R::zero_c(); plan.scratch_len()];
        let mut src = vec![R::zero_r(); total];
        let mut mid = vec![R::zero_r(); total];
        if seed_mid {
            for (i, slot) in mid.iter_mut().enumerate() {
                *slot = R::sample_real(i);
            }
        } else {
            for (i, slot) in src.iter_mut().enumerate() {
                *slot = R::sample_real(i);
            }
        }
        Ok(State {
            plan,
            src,
            mid,
            dst: vec![R::zero_r(); total],
            emb,
            scratch,
        })
    };

    measure_local(
        mode,
        || build(false),
        || build(true),
        |s| {
            s.plan
                .forward(&s.src, &mut s.mid, &mut s.emb, &mut s.scratch)
                .map_err(|e| e.to_string())
        },
        |s| check_r2r_1d_mode::<R>(len, kind, &s.mid),
        |s| {
            s.plan
                .inverse(&s.mid, &mut s.dst, &mut s.emb, &mut s.scratch)
                .map_err(|e| e.to_string())
        },
        |s| {
            R::check_real_fn(
                "r2r_1d",
                &s.dst,
                total,
                R::sample_real,
                len.saturating_mul(2),
            )
        },
    )
}

fn check_dht_1d_mode<R: BenchScalar>(len: usize, line: &[R]) -> Result<(), String> {
    let k = usize::from(len > 1);
    let want: f64 = (0..len)
        .map(|j| {
            let angle = TAU * (j as f64) * (k as f64) / (len as f64);
            R::to_f64(R::sample_real(j)) * (angle.cos() + angle.sin())
        })
        .sum();
    let got = R::to_f64(line[k]);
    let tol = R::tol() * (1.0 + len as f64) * (1.0 + want.abs());
    if !got.is_finite() || (got - want).abs() > tol {
        return Err(format!("MISMATCH dht_1d mode {k}: got {got}, want {want}"));
    }
    Ok(())
}

#[cfg(not(measured_e2))]
fn eval_dht_1d<R>(
    len: usize,
    batch: usize,
    use_fftw: bool,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + R2rScalar<Real = R>,
{
    let total = len.checked_mul(batch).ok_or("size overflow")?;
    struct State<R: FftReal + R2rScalar<Real = R>> {
        plan: LocalDhtPlan<R>,
        src: Vec<R>,
        mid: Vec<R>,
        dst: Vec<R>,
        emb: Vec<Complex<R>>,
        scratch: Vec<Complex<R>>,
    }
    let build = |seed_mid: bool| -> Result<State<R>, String> {
        let plan = if use_fftw {
            LocalDhtPlan::<R>::new_fftw(len, PlanOptions::default()).map_err(|e| e.to_string())?
        } else {
            LocalDhtPlan::<R>::new(len).map_err(|e| e.to_string())?
        };
        let emb = vec![R::zero_c(); plan.embedding_len()];
        let scratch = vec![R::zero_c(); plan.scratch_len()];
        let mut src = vec![R::zero_r(); total];
        let mut mid = vec![R::zero_r(); total];
        if seed_mid {
            for (i, slot) in mid.iter_mut().enumerate() {
                *slot = R::sample_real(i);
            }
        } else {
            for (i, slot) in src.iter_mut().enumerate() {
                *slot = R::sample_real(i);
            }
        }
        Ok(State {
            plan,
            src,
            mid,
            dst: vec![R::zero_r(); total],
            emb,
            scratch,
        })
    };

    measure_local(
        mode,
        || build(false),
        || build(true),
        |s| {
            s.plan
                .forward(&s.src, &mut s.mid, &mut s.emb, &mut s.scratch)
                .map_err(|e| e.to_string())
        },
        |s| check_dht_1d_mode::<R>(len, &s.mid),
        |s| {
            s.plan
                .inverse(&s.mid, &mut s.dst, &mut s.emb, &mut s.scratch)
                .map_err(|e| e.to_string())
        },
        |s| R::check_real_fn("dht_1d", &s.dst, total, R::sample_real, len),
    )
}

pub(crate) fn asymmetric_mode_3d(dims: [usize; 3]) -> [usize; 3] {
    [
        if dims[0] >= 3 { 1 } else { 0 },
        if dims[1] >= 5 {
            2
        } else {
            usize::from(dims[1] > 1)
        },
        if dims[2] >= 7 {
            3
        } else {
            usize::from(dims[2] > 1)
        },
    ]
}

fn check_local_3d_fourier_mode<R: BenchScalar>(
    dims: [usize; 3],
    spectrum: &[Complex<R>],
) -> Result<(), String> {
    let vol = dims[0] * dims[1] * dims[2];
    let [k0, k1, k2] = asymmetric_mode_3d(dims);
    let mut want_re = 0.0_f64;
    let mut want_im = 0.0_f64;
    for i2 in 0..dims[2] {
        for i1 in 0..dims[1] {
            for i0 in 0..dims[0] {
                let idx = i0 + dims[0] * (i1 + dims[1] * i2);
                let v = R::sample_complex(idx);
                let theta = TAU
                    * ((i0 as f64) * (k0 as f64) / (dims[0] as f64)
                        + (i1 as f64) * (k1 as f64) / (dims[1] as f64)
                        + (i2 as f64) * (k2 as f64) / (dims[2] as f64));
                let (c, sn) = (theta.cos(), -theta.sin());
                let (vr, vi) = (R::to_f64(v.re), R::to_f64(v.im));
                want_re += vr * c - vi * sn;
                want_im += vr * sn + vi * c;
            }
        }
    }
    let got = spectrum[k0 + dims[0] * (k1 + dims[1] * k2)];
    let (gr, gi) = (R::to_f64(got.re), R::to_f64(got.im));
    let tol = R::mode_tol() * (1.0 + vol as f64).sqrt() * (1.0 + want_re.abs() + want_im.abs());
    if !gr.is_finite()
        || !gi.is_finite()
        || (gr - want_re).abs() > tol
        || (gi - want_im).abs() > tol
    {
        return Err(format!(
            "MISMATCH c2c_nd_inplace mode ({k0},{k1},{k2}): got ({gr}, {gi}), want ({want_re}, {want_im}), tol={tol:e}"
        ));
    }
    Ok(())
}

fn eval_c2c_nd_inplace<R: BenchScalar + FftReal + NdC2cScalar>(
    dims: [usize; 3],
    batch: usize,
    mode: Mode,
) -> Result<CellOutcome, String> {
    let shape = [dims[0], dims[1], dims[2], batch];
    let total: usize = shape.iter().product();
    let vol = dims[0] * dims[1] * dims[2];
    let build = |window: Option<&mut alloc_counter::PeakWindow>| R::nd_build(shape, total, window);

    measure_local_nd(
        mode,
        build,
        build,
        R::nd_forward,
        |s| check_local_3d_fourier_mode::<R>(dims, R::nd_buf(s)),
        R::nd_inverse,
        |s| {
            R::check_complex_fn(
                "c2c_nd_inplace",
                R::nd_buf(s),
                total,
                R::sample_complex,
                vol,
            )
        },
    )
}

/// Plan state for one `c2c_nd_inplace` arm. Both arms use the same shape, input,
/// and normalization, and keep their plan and buffer across calls.
///
/// `window` is the gate window that hands the plan its empty engine, so the candidate arm can
/// price that engine separately from everything the plan adds on top of it.
pub(crate) trait NdC2cScalar: Sized {
    type State;
    fn nd_build(
        shape: [usize; 4],
        total: usize,
        window: Option<&mut alloc_counter::PeakWindow>,
    ) -> Result<Self::State, String>;
    fn nd_buf(state: &Self::State) -> &[Complex<Self>];
    fn nd_forward(state: &mut Self::State) -> Result<(), String>;
    fn nd_inverse(state: &mut Self::State) -> Result<(), String>;
}

/// `T0` arm: `LocalC2cNdPlan` over the same `[n0, n1, n2, batch]` column-major buffer.
#[cfg(not(measured_tenferro))]
impl<R: BenchScalar + FftReal> NdC2cScalar for R {
    type State = T0NdState<R>;

    fn nd_build(
        shape: [usize; 4],
        total: usize,
        _window: Option<&mut alloc_counter::PeakWindow>,
    ) -> Result<Self::State, String> {
        let plan =
            LocalC2cNdPlan::<R>::new_col_major(&shape, &[0, 1, 2]).map_err(|e| e.to_string())?;
        let buf = (0..total).map(R::sample_complex).collect();
        Ok(T0NdState { plan, buf })
    }

    fn nd_buf(state: &Self::State) -> &[Complex<R>] {
        &state.buf
    }

    fn nd_forward(state: &mut Self::State) -> Result<(), String> {
        state
            .plan
            .forward(&mut state.buf)
            .map_err(|e| e.to_string())
    }

    fn nd_inverse(state: &mut Self::State) -> Result<(), String> {
        state
            .plan
            .inverse(&mut state.buf)
            .map_err(|e| e.to_string())
    }
}

#[cfg(not(measured_tenferro))]
pub(crate) struct T0NdState<R: FftReal> {
    plan: LocalC2cNdPlan<R>,
    buf: Vec<Complex<R>>,
}

/// Candidate arm: tenferro's in-place N-D C2C over a borrowed column-major view. The
/// `TensorScalar` bound lives on this impl because a `#[cfg]`'d where-clause is unstable.
#[cfg(measured_tenferro)]
impl<R> NdC2cScalar for R
where
    R: BenchScalar + FftReal,
    Complex<R>: tenferro_tensor::TensorScalar,
{
    type State = TenferroNdState<R>;

    fn nd_build(
        shape: [usize; 4],
        total: usize,
        mut window: Option<&mut alloc_counter::PeakWindow>,
    ) -> Result<Self::State, String> {
        let mut state = TenferroNdState {
            engine: alloc_counter::capture_empty_cpu_engine(window.as_deref_mut()),
            fft: tenferro_fft::FftExecutor::default(),
            // `Backward` is the declared `LocalC2cNdPlan` normalization: unnormalized
            // forward, inverse divided by the transformed volume.
            options: tenferro_fft::FftnOptions::default()
                .axes(vec![0, 1, 2])
                .norm(tenferro_fft::FftNorm::Backward),
            shape,
            strides: [
                1,
                shape[0] as isize,
                (shape[0] * shape[1]) as isize,
                (shape[0] * shape[1] * shape[2]) as isize,
            ],
            buf: vec![R::zero_c(); total],
        };
        // The executor allocates its per-shape plan and scratch on the first call of each
        // direction, so warm both directions once on this same buffer here: the setup lands
        // in the plan window and its peak, and every measured call is steady state.
        state.run(true)?;
        state.run(false)?;
        if let Some(window) = window {
            window.record_plan_ready();
        }
        for (i, slot) in state.buf.iter_mut().enumerate() {
            *slot = R::sample_complex(i);
        }
        Ok(state)
    }

    fn nd_buf(state: &Self::State) -> &[Complex<R>] {
        &state.buf
    }

    fn nd_forward(state: &mut Self::State) -> Result<(), String> {
        state.run(true)
    }

    fn nd_inverse(state: &mut Self::State) -> Result<(), String> {
        state.run(false)
    }
}

#[cfg(measured_tenferro)]
pub(crate) struct TenferroNdState<R: FftReal> {
    engine: tenferro_cpu::CpuEngine,
    fft: tenferro_fft::FftExecutor,
    options: tenferro_fft::FftnOptions,
    shape: [usize; 4],
    strides: [isize; 4],
    buf: Vec<Complex<R>>,
}

#[cfg(measured_tenferro)]
impl<R> TenferroNdState<R>
where
    R: FftReal,
    Complex<R>: tenferro_tensor::TensorScalar,
{
    fn run(&mut self, forward: bool) -> Result<(), String> {
        use tenferro_tensor::{TypedTensorViewMut, TypedTensorWrite};

        let Self {
            engine,
            fft,
            options,
            shape,
            strides,
            buf,
        } = self;
        let view = TypedTensorViewMut::from_slice(*shape, *strides, 0, &mut buf[..])
            .map_err(|e| e.to_string())?;
        let data = TypedTensorWrite::from_view(view).into_tensor_write();
        let result = if forward {
            fft.fftn_in_place(data, options, engine)
        } else {
            fft.ifftn_in_place(data, options, engine)
        };
        result.map_err(|e| e.to_string())
    }
}

fn eval_local_transpose_3d<R: BenchScalar + FftReal>(
    world: &SimpleCommunicator,
    dims: [usize; 3],
    batch: usize,
    mode: Mode,
) -> Result<CellOutcome, String> {
    if world.size() != 1 {
        return Err(format!(
            "local_transpose requires 1 MPI rank, got {}",
            world.size()
        ));
    }
    let topology = MpiTopology::<1>::new(world, [1]).map_err(|e| e.to_string())?;
    let p_src = Pencil::<3, 1>::new(Arc::clone(&topology), dims, [0]).map_err(|e| e.to_string())?;
    let p_mid = p_src
        .with_permutation(AxisPermutation::new([1, 2, 0]).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let extra = ExtraShape::new([batch]).map_err(|e| e.to_string())?;
    let total = dims[0] * dims[1] * dims[2] * batch;

    struct State<R> {
        fwd: LocalTransposePlan<3, 1>,
        rev: LocalTransposePlan<3, 1>,
        src: PencilArray<R, 3, 1>,
        mid: PencilArray<R, 3, 1>,
        dst: PencilArray<R, 3, 1>,
    }

    let build = |seed_mid: bool| -> Result<State<R>, String> {
        let fwd = LocalTransposePlan::new(Arc::clone(&p_src), Arc::clone(&p_mid))
            .map_err(|e| e.to_string())?;
        let rev = LocalTransposePlan::new(Arc::clone(&p_mid), Arc::clone(&p_src))
            .map_err(|e| e.to_string())?;
        let mut src = PencilArray::from_elem(Arc::clone(&p_src), extra.clone(), R::zero_r())
            .map_err(|e| e.to_string())?;
        let mut mid = PencilArray::from_elem(Arc::clone(&p_mid), extra.clone(), R::zero_r())
            .map_err(|e| e.to_string())?;
        if seed_mid {
            for (i, slot) in mid.as_mut_slice().iter_mut().enumerate() {
                *slot = R::sample_real(i);
            }
        } else {
            for (i, slot) in src.as_mut_slice().iter_mut().enumerate() {
                *slot = R::sample_real(i);
            }
        }
        let dst = PencilArray::from_elem(Arc::clone(&p_src), extra.clone(), R::zero_r())
            .map_err(|e| e.to_string())?;
        Ok(State {
            fwd,
            rev,
            src,
            mid,
            dst,
        })
    };

    measure_local(
        mode,
        || build(false),
        || build(true),
        |s| {
            s.fwd
                .execute_views(s.src.view(), s.mid.view_mut())
                .map_err(|e| e.to_string())
        },
        |s| {
            for b in 0..batch {
                for i2 in 0..dims[2] {
                    for i1 in 0..dims[1] {
                        for i0 in 0..dims[0] {
                            let src_idx = i0 + dims[0] * (i1 + dims[1] * (i2 + dims[2] * b));
                            let mid_idx = i1 + dims[1] * (i2 + dims[2] * (i0 + dims[0] * b));
                            if R::to_f64(s.mid.as_slice()[mid_idx])
                                != R::to_f64(R::sample_real(src_idx))
                            {
                                return Err(format!(
                                    "MISMATCH local_transpose mid[{mid_idx}] != src[{src_idx}]"
                                ));
                            }
                        }
                    }
                }
            }
            Ok(())
        },
        |s| {
            s.rev
                .execute_views(s.mid.view(), s.dst.view_mut())
                .map_err(|e| e.to_string())
        },
        |s| {
            R::check_real_fn(
                "local_transpose",
                s.dst.as_slice(),
                total,
                R::sample_real,
                1,
            )
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asymmetric_3d_mode_rejects_zeroed_or_axis_swapped_f32_spectrum() {
        let dims = [32_usize, 32, 32];
        let shape = [dims[0], dims[1], dims[2], 1];
        let total: usize = shape.iter().product();
        let mut st = f32::nd_build(shape, total, None).unwrap();
        f32::nd_forward(&mut st).unwrap();
        let buf = f32::nd_buf(&st);
        assert!(check_local_3d_fourier_mode::<f32>(dims, buf).is_ok());

        let idx_123 = 1 + dims[0] * (2 + dims[1] * 3);
        let idx_321 = 3 + dims[0] * (2 + dims[1]);
        let mut swapped = buf.to_vec();
        swapped.swap(idx_123, idx_321);
        assert!(check_local_3d_fourier_mode::<f32>(dims, &swapped).is_err());

        let mut zeroed = buf.to_vec();
        zeroed[idx_123] = Complex::new(0.0, 0.0);
        assert!(check_local_3d_fourier_mode::<f32>(dims, &zeroed).is_err());
    }
}
