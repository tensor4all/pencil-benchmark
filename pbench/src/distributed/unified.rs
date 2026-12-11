//! Candidate-only `MpiFftPlan` arms of the distributed cells whose dtype and shape match
//! an existing legacy workload.
//!
//! Every arm keeps the legacy cell key, seeding, oracles, and measurement harness.
//! A cell this module does not claim stays on the legacy dispatch.
//!
//! The `fftw` row of a claimed spectral cell runs here too, on a plan built over an engine
//! carrying tenferro's FFTW provider, so one candidate process never holds both a native
//! unified plan and a legacy native plan. Two exceptions keep their own route: the
//! real-to-real families declare the suite's documented `E2` blind spot on that row instead
//! of reporting a fallback number, and every `dist_mixed_*` family stays legacy because no
//! unified mixed plan exists. `pbench-launch` runs those two routes in separate MPI
//! processes for that reason.

use std::num::NonZeroUsize;
use std::sync::Arc;

use mpi::datatype::Equivalence;
use mpi::topology::{Communicator, SimpleCommunicator};
use num_complex::Complex;
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_fft::{
    C2cPlan, C2rPlan, CpuEngine, DhtPlan, DhtnOptions, DistributedLayout, FftNorm, FftReal,
    FftnOptions, Fftw, FftwPlanning, MpiFftError, MpiFftInPlaceArray, MpiFftPlan, MpiFftRunOptions,
    MpiFftWorkspace, R2cPlan, R2rKind, R2rPlan, R2rnOptions, TransposeMethod,
};
use tenferro_tensor::TensorScalar;

use super::{
    AxisKernel, DistCellSpec, assert_dist_mode_001_complex, assert_dist_mode_001_real,
    check_analytic_3d_c2r_real, check_analytic_3d_hermitian_spec, check_dist_complex_fn,
    check_dist_real_fn, compute_expected_mode_001_complex, compute_expected_mode_001_real,
    dist_measure_inplace, dist_measure_oop, sample_rank_complex, sample_rank_real,
    seed_analytic_3d_hermitian, seed_complex_slice, seed_real_slice,
};
use crate::alloc_counter;
use crate::{BenchScalar, CellOutcome, Mode};

fn layout(method: TransposeMethod) -> DistributedLayout {
    DistributedLayout {
        transpose_method: method,
        ..DistributedLayout::default()
    }
}

/// The FFT provider a cell's row selects.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Provider {
    /// The backend's own portable kernels, as in the `rustfft` row.
    Cpu,
    /// tenferro's runtime-loaded FFTW, as in the `fftw` row.
    Fftw,
}

/// The serial CPU engine the caller hands to `*_with_engine`.
///
/// Gate windows preserve the full peak and record engine and FFTW setup separately.
/// The failure travels to the constructor as a `Result` so a rank that cannot load the
/// provider fails the collective instead of quietly returning a CPU plan its peers would
/// not agree to.
fn engine(
    provider: Provider,
    mut window: Option<&mut alloc_counter::PeakWindow>,
) -> Result<CpuEngine, MpiFftError> {
    let mut engine = alloc_counter::capture_empty_cpu_engine(window.as_deref_mut());
    if provider == Provider::Fftw {
        let before = window.as_ref().map(|_| alloc_counter::snapshot());
        Fftw::load(FftwPlanning::Estimate, NonZeroUsize::MIN)?.install(&mut engine);
        if let Some((window, before)) = window.zip(before) {
            window.record_fftw_install(before);
        }
    }
    Ok(engine)
}

fn assert_same_route(
    label: &str,
    got: (&Arc<Pencil<3, 2>>, &Arc<Pencil<3, 2>>, &ExtraShape),
    want: (&Arc<Pencil<3, 2>>, &Arc<Pencil<3, 2>>, &ExtraShape),
) -> Result<(), String> {
    for (name, g, w) in [("input", got.0, want.0), ("output", got.1, want.1)] {
        if !g.same_layout(w.as_ref()) {
            return Err(format!(
                "MISMATCH {label}: unified {name} pencil {:?} does not match the legacy route {:?}",
                g.global_shape(),
                w.global_shape()
            ));
        }
    }
    if got.2 != want.2 {
        return Err(format!(
            "MISMATCH {label}: unified extra shape {:?} does not match the legacy route {:?}",
            got.2.dimensions(),
            want.2.dimensions()
        ));
    }
    Ok(())
}

fn c2c_plan<R>(
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: &ExtraShape,
    method: TransposeMethod,
    provider: Provider,
    window: Option<&mut alloc_counter::PeakWindow>,
) -> Result<MpiFftPlan<Complex<R>, Complex<R>, 3, 2>, String>
where
    R: FftReal,
    Complex<R>: Equivalence + TensorScalar,
{
    let engine = engine(provider, window);
    let input = Pencil::new_default(Arc::clone(topology), dims).map_err(|e| e.to_string())?;
    MpiFftPlan::fftn_with_engine(
        input,
        extra.clone(),
        &FftnOptions::default(),
        layout(method),
        engine,
    )
    .map_err(|e| e.to_string())
}

fn r2c_plan<R>(
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: &ExtraShape,
    method: TransposeMethod,
    provider: Provider,
    window: Option<&mut alloc_counter::PeakWindow>,
) -> Result<MpiFftPlan<R, Complex<R>, 3, 2>, String>
where
    R: FftReal + TensorScalar,
    Complex<R>: Equivalence + TensorScalar,
{
    let engine = engine(provider, window);
    let input = Pencil::new_default(Arc::clone(topology), dims).map_err(|e| e.to_string())?;
    // The real axis is listed last, so axis 0 is the reduction axis, as in `R2cPlan`.
    MpiFftPlan::rfftn_with_engine(
        input,
        extra.clone(),
        &FftnOptions::default().axes(vec![1, 2, 0]),
        layout(method),
        engine,
    )
    .map_err(|e| e.to_string())
}

fn c2r_plan<R>(
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: &ExtraShape,
    method: TransposeMethod,
    provider: Provider,
    window: Option<&mut alloc_counter::PeakWindow>,
) -> Result<MpiFftPlan<Complex<R>, R, 3, 2>, String>
where
    R: FftReal + TensorScalar,
    Complex<R>: Equivalence + TensorScalar,
{
    let engine = engine(provider, window);
    let complex_shape = [dims[0] / 2 + 1, dims[1], dims[2]];
    let input =
        Pencil::new_default(Arc::clone(topology), complex_shape).map_err(|e| e.to_string())?;
    // `Forward` leaves the complex-to-real direction unnormalized and normalizes the
    // real-to-complex direction, which is `C2rPlan`'s declared contract.
    MpiFftPlan::irfftn_with_engine(
        input,
        extra.clone(),
        &FftnOptions::default()
            .axes(vec![1, 2, 0])
            .shape(Some(vec![dims[1], dims[2], dims[0]]))
            .norm(FftNorm::Forward),
        layout(method),
        engine,
    )
    .map_err(|e| e.to_string())
}

/// The cells this module claims, and the arm that runs each one.
#[derive(Clone, Copy)]
enum Claim {
    C2cOop,
    C2cInplace,
    R2cOop,
    C2rOop,
    RealSame(RealSame, bool),
}

impl Claim {
    fn of(family: &str) -> Option<Self> {
        match family {
            "dist_c2c_a2a" | "dist_c2c_p2p" | "dist_c2c_rank9_a2a" | "dist_c2c_rank9_p2p" => {
                Some(Self::C2cOop)
            }
            "dist_c2c_inplace_a2a"
            | "dist_c2c_inplace_p2p"
            | "dist_c2c_rank9_inplace_a2a"
            | "dist_c2c_rank9_inplace_p2p" => Some(Self::C2cInplace),
            "dist_r2c_a2a" | "dist_r2c_p2p" => Some(Self::R2cOop),
            "dist_c2r_a2a" | "dist_c2r_p2p" => Some(Self::C2rOop),
            other => RealSame::cell(other).map(|(kind, in_place)| Self::RealSame(kind, in_place)),
        }
    }
}

/// Runs one claimed FFT cell on [`MpiFftPlan`] with the provider its row selects, or returns
/// `None` when the cell stays on the legacy dispatch.
pub(super) fn run_matched<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    spec: DistCellSpec<'_>,
) -> Result<Option<CellOutcome>, String>
where
    R: BenchScalar + FftReal + Equivalence + TensorScalar,
    Complex<R>: Equivalence + TensorScalar,
{
    let Some(claim) = Claim::of(spec.family) else {
        return Ok(None);
    };
    let provider = match spec.row {
        "rustfft" => Provider::Cpu,
        "fftw" => Provider::Fftw,
        other => return Err(format!("unknown engine row {other:?}")),
    };
    if matches!(claim, Claim::RealSame(..)) && provider == Provider::Fftw {
        // No unified FFTW real-to-real kernel exists yet (`E2`). A legacy FFTW number, or a
        // CPU number under this row, would claim a kernel that did not run.
        return Ok(Some(CellOutcome::Skipped(FFTW_REAL_SAME_SKIP.to_string())));
    }
    if provider == Provider::Fftw && !spec.fftw_ok {
        return Ok(Some(CellOutcome::Skipped(
            FFTW_UNAVAILABLE_SKIP.to_string(),
        )));
    }
    let dims = spec.shape.dims3()?;
    let extra = super::cell_extra(spec)?;
    let method = super::cell_method(spec.family);
    let mode = spec.mode;
    let outcome = match claim {
        Claim::C2cOop => c2c_oop::<R>(world, topology, dims, extra, method, provider, mode)?,
        Claim::C2cInplace => {
            c2c_inplace::<R>(world, topology, dims, extra, method, provider, mode)?
        }
        Claim::R2cOop => r2c_oop::<R>(world, topology, dims, extra, method, provider, mode)?,
        Claim::C2rOop => c2r_oop::<R>(world, topology, dims, extra, method, provider, mode)?,
        Claim::RealSame(kind, in_place) => {
            if in_place {
                real_same_inplace::<R>(kind, world, topology, dims, extra, method, mode)?
            } else {
                real_same_oop::<R>(kind, world, topology, dims, extra, method, mode)?
            }
        }
    };
    Ok(Some(outcome))
}

fn c2c_oop<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: ExtraShape,
    method: TransposeMethod,
    provider: Provider,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + Equivalence + TensorScalar,
    Complex<R>: Equivalence + TensorScalar,
{
    let rank = world.rank() as usize;
    let vol = dims[0] * dims[1] * dims[2];
    {
        // Route calibration sits outside every allocation and timing window.
        let legacy = C2cPlan::<R, 3, 2>::from_shape_with_method(
            Arc::clone(topology),
            dims,
            extra.clone(),
            method,
        )
        .map_err(|e| e.to_string())?;
        let unified = c2c_plan::<R>(topology, dims, &extra, method, provider, None)?;
        assert_same_route(
            "dist_c2c_oop",
            (unified.input_pencil(), unified.output_pencil(), &extra),
            (legacy.input_pencil(), legacy.output_pencil(), &extra),
        )?;
    }

    struct State<R: FftReal> {
        plan: MpiFftPlan<Complex<R>, Complex<R>, 3, 2>,
        src: PencilArray<Complex<R>, 3, 2>,
        mid: PencilArray<Complex<R>, 3, 2>,
        dst: PencilArray<Complex<R>, 3, 2>,
        ws: MpiFftWorkspace<Complex<R>, 3, 2>,
    }
    let build = |seed_mid: bool,
                 mut window: Option<&mut alloc_counter::PeakWindow>|
     -> Result<State<R>, String> {
        let plan = c2c_plan::<R>(
            topology,
            dims,
            &extra,
            method,
            provider,
            window.as_deref_mut(),
        )?;
        if let Some(window) = window {
            window.record_plan_ready();
        }
        let mut src =
            PencilArray::from_elem(Arc::clone(plan.input_pencil()), extra.clone(), R::zero_c())
                .map_err(|e| e.to_string())?;
        let mut mid =
            PencilArray::from_elem(Arc::clone(plan.output_pencil()), extra.clone(), R::zero_c())
                .map_err(|e| e.to_string())?;
        if seed_mid {
            seed_complex_slice(rank, mid.as_mut_slice());
        } else {
            seed_complex_slice(rank, src.as_mut_slice());
        }
        let dst =
            PencilArray::from_elem(Arc::clone(plan.input_pencil()), extra.clone(), R::zero_c())
                .map_err(|e| e.to_string())?;
        let ws = plan.allocate_workspace().map_err(|e| e.to_string())?;
        Ok(State {
            plan,
            src,
            mid,
            dst,
            ws,
        })
    };

    let run = MpiFftRunOptions::default();
    dist_measure_oop(
        (world, mode),
        build,
        |w, s| compute_expected_mode_001_complex(w, s.src.view(), dims, [AxisKernel::Fft; 3]),
        |s| {
            s.plan
                .forward_into(&s.src, &mut s.mid, &mut s.ws, &run)
                .map(|_| ())
                .map_err(|e| e.to_string())
        },
        |w, s, want| assert_dist_mode_001_complex(w, "dist_c2c_oop", s.mid.view(), dims, want, vol),
        |s| {
            s.plan
                .inverse_into(&s.mid, &mut s.dst, &mut s.ws, &run)
                .map(|_| ())
                .map_err(|e| e.to_string())
        },
        |w, s| {
            let n = s.dst.len();
            check_dist_complex_fn(
                w,
                "dist_c2c_oop",
                s.dst.as_slice(),
                n,
                |i| sample_rank_complex(rank, i),
                vol,
            )
        },
    )
}

fn c2c_inplace<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: ExtraShape,
    method: TransposeMethod,
    provider: Provider,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + Equivalence + TensorScalar,
    Complex<R>: Equivalence + TensorScalar,
{
    let rank = world.rank() as usize;
    let vol = dims[0] * dims[1] * dims[2];
    {
        let legacy = C2cPlan::<R, 3, 2>::from_shape_with_method(
            Arc::clone(topology),
            dims,
            extra.clone(),
            method,
        )
        .map_err(|e| e.to_string())?;
        let unified = c2c_plan::<R>(topology, dims, &extra, method, provider, None)?;
        assert_same_route(
            "dist_c2c_inplace",
            (unified.input_pencil(), unified.output_pencil(), &extra),
            (legacy.input_pencil(), legacy.output_pencil(), &extra),
        )?;
    }

    struct State<R: FftReal> {
        plan: MpiFftPlan<Complex<R>, Complex<R>, 3, 2>,
        arr: MpiFftInPlaceArray<Complex<R>, 3, 2>,
        ws: MpiFftWorkspace<Complex<R>, 3, 2>,
    }
    let run = MpiFftRunOptions::default();
    dist_measure_inplace(
        (world, mode),
        |mut window: Option<&mut alloc_counter::PeakWindow>| {
            let plan = c2c_plan::<R>(
                topology,
                dims,
                &extra,
                method,
                provider,
                window.as_deref_mut(),
            )?;
            if let Some(window) = window {
                window.record_plan_ready();
            }
            let mut arr = plan.allocate_in_place().map_err(|e| e.to_string())?;
            {
                let mut v = arr.view_mut().map_err(|e| e.to_string())?;
                seed_complex_slice(rank, v.as_mut_slice());
            }
            let ws = plan
                .allocate_in_place_workspace()
                .map_err(|e| e.to_string())?;
            Ok(State { plan, arr, ws })
        },
        |w, s| {
            let view = s.arr.view().map_err(|e| e.to_string())?;
            compute_expected_mode_001_complex(w, view, dims, [AxisKernel::Fft; 3])
        },
        |s| {
            s.plan
                .forward_in_place(&mut s.arr, &mut s.ws, &run)
                .map(|_| ())
                .map_err(|e| e.to_string())
        },
        |w, s, want| {
            let view = s.arr.view().map_err(|e| e.to_string())?;
            assert_dist_mode_001_complex(w, "dist_c2c_inplace", view, dims, want, vol)
        },
        |s| {
            s.plan
                .inverse_in_place(&mut s.arr, &mut s.ws, &run)
                .map(|_| ())
                .map_err(|e| e.to_string())
        },
        |w, s| {
            let view = s.arr.view().map_err(|e| e.to_string())?;
            let n = view.as_slice().len();
            check_dist_complex_fn(
                w,
                "dist_c2c_inplace",
                view.as_slice(),
                n,
                |i| sample_rank_complex(rank, i),
                vol,
            )
        },
    )
}

fn r2c_oop<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: ExtraShape,
    method: TransposeMethod,
    provider: Provider,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + Equivalence + TensorScalar,
    Complex<R>: Equivalence + TensorScalar,
{
    let rank = world.rank() as usize;
    let vol = dims[0] * dims[1] * dims[2];
    {
        let legacy = R2cPlan::<R, 3, 2>::from_shape_with_method(
            Arc::clone(topology),
            dims,
            extra.clone(),
            method,
        )
        .map_err(|e| e.to_string())?;
        let unified = r2c_plan::<R>(topology, dims, &extra, method, provider, None)?;
        assert_same_route(
            "dist_r2c_oop",
            (unified.input_pencil(), unified.output_pencil(), &extra),
            (legacy.input_pencil(), legacy.output_pencil(), &extra),
        )?;
    }

    struct State<R: FftReal> {
        plan: MpiFftPlan<R, Complex<R>, 3, 2>,
        src: PencilArray<R, 3, 2>,
        mid: PencilArray<Complex<R>, 3, 2>,
        dst: PencilArray<R, 3, 2>,
        ws: MpiFftWorkspace<Complex<R>, 3, 2, R>,
    }
    let build = |seed_mid: bool,
                 mut window: Option<&mut alloc_counter::PeakWindow>|
     -> Result<State<R>, String> {
        let plan = r2c_plan::<R>(
            topology,
            dims,
            &extra,
            method,
            provider,
            window.as_deref_mut(),
        )?;
        if let Some(window) = window {
            window.record_plan_ready();
        }
        let mut src =
            PencilArray::from_elem(Arc::clone(plan.input_pencil()), extra.clone(), R::zero_r())
                .map_err(|e| e.to_string())?;
        let mut mid =
            PencilArray::from_elem(Arc::clone(plan.output_pencil()), extra.clone(), R::zero_c())
                .map_err(|e| e.to_string())?;
        seed_real_slice(rank, src.as_mut_slice());
        if seed_mid {
            seed_analytic_3d_hermitian(&mut mid, dims);
        }
        let dst =
            PencilArray::from_elem(Arc::clone(plan.input_pencil()), extra.clone(), R::zero_r())
                .map_err(|e| e.to_string())?;
        let ws = plan.allocate_workspace().map_err(|e| e.to_string())?;
        Ok(State {
            plan,
            src,
            mid,
            dst,
            ws,
        })
    };

    let run = MpiFftRunOptions::default();
    dist_measure_oop(
        (world, mode),
        build,
        |w, s| compute_expected_mode_001_real(w, s.src.view(), dims, [AxisKernel::Fft; 3]),
        |s| {
            s.plan
                .forward_into(&s.src, &mut s.mid, &mut s.ws, &run)
                .map(|_| ())
                .map_err(|e| e.to_string())
        },
        |w, s, want| assert_dist_mode_001_complex(w, "dist_r2c_oop", s.mid.view(), dims, want, vol),
        |s| {
            s.plan
                .inverse_into(&s.mid, &mut s.dst, &mut s.ws, &run)
                .map(|_| ())
                .map_err(|e| e.to_string())
        },
        |w, s| {
            let n = s.dst.len();
            check_dist_real_fn(
                w,
                "dist_r2c_oop",
                s.dst.as_slice(),
                n,
                |i| sample_rank_real(rank, i),
                vol,
            )
        },
    )
}

fn c2r_oop<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: ExtraShape,
    method: TransposeMethod,
    provider: Provider,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + Equivalence + TensorScalar,
    Complex<R>: Equivalence + TensorScalar,
{
    let rank = world.rank() as usize;
    let vol = dims[0] * dims[1] * dims[2];
    {
        let complex_shape = [dims[0] / 2 + 1, dims[1], dims[2]];
        let legacy = C2rPlan::<R, 3, 2>::from_shape_with_selection_and_layout(
            Arc::clone(topology),
            complex_shape,
            dims[0],
            extra.clone(),
            pencil_fft::AxisSelection::all(),
            layout(method),
        )
        .map_err(|e| e.to_string())?;
        let unified = c2r_plan::<R>(topology, dims, &extra, method, provider, None)?;
        assert_same_route(
            "dist_c2r_oop",
            (unified.input_pencil(), unified.output_pencil(), &extra),
            (legacy.input_pencil(), legacy.output_pencil(), &extra),
        )?;
    }

    struct State<R: FftReal> {
        plan: MpiFftPlan<Complex<R>, R, 3, 2>,
        spec_src: PencilArray<Complex<R>, 3, 2>,
        real_mid: PencilArray<R, 3, 2>,
        spec_dst: PencilArray<Complex<R>, 3, 2>,
        ws: MpiFftWorkspace<Complex<R>, 3, 2, R>,
    }
    let build = |seed_real_for_inv: bool,
                 mut window: Option<&mut alloc_counter::PeakWindow>|
     -> Result<State<R>, String> {
        let plan = c2r_plan::<R>(
            topology,
            dims,
            &extra,
            method,
            provider,
            window.as_deref_mut(),
        )?;
        if let Some(window) = window {
            window.record_plan_ready();
        }
        let mut spec_src =
            PencilArray::from_elem(Arc::clone(plan.input_pencil()), extra.clone(), R::zero_c())
                .map_err(|e| e.to_string())?;
        let mut real_mid =
            PencilArray::from_elem(Arc::clone(plan.output_pencil()), extra.clone(), R::zero_r())
                .map_err(|e| e.to_string())?;
        seed_analytic_3d_hermitian(&mut spec_src, dims);
        if seed_real_for_inv {
            seed_real_slice(rank, real_mid.as_mut_slice());
        }
        let spec_dst =
            PencilArray::from_elem(Arc::clone(plan.input_pencil()), extra.clone(), R::zero_c())
                .map_err(|e| e.to_string())?;
        let ws = plan.allocate_workspace().map_err(|e| e.to_string())?;
        Ok(State {
            plan,
            spec_src,
            real_mid,
            spec_dst,
            ws,
        })
    };

    let run = MpiFftRunOptions::default();
    dist_measure_oop(
        (world, mode),
        build,
        |_w, _s| Ok(()),
        |s| {
            s.plan
                .forward_into(&s.spec_src, &mut s.real_mid, &mut s.ws, &run)
                .map(|_| ())
                .map_err(|e| e.to_string())
        },
        |w, s, ()| check_analytic_3d_c2r_real(w, "dist_c2r_fwd_oracle", &s.real_mid, dims, vol),
        |s| {
            s.plan
                .inverse_into(&s.real_mid, &mut s.spec_dst, &mut s.ws, &run)
                .map(|_| ())
                .map_err(|e| e.to_string())
        },
        |w, s| check_analytic_3d_hermitian_spec(w, "dist_c2r_roundtrip", &s.spec_dst, dims, vol),
    )
}

/// The suite's declared `fftw` + R2R/DHT blind spot, recorded as the skip note.
const FFTW_REAL_SAME_SKIP: &str = "unified-engine fftw R2R/DHT lands in E2";

/// The legacy route's note for a row whose provider is not available on every rank.
const FFTW_UNAVAILABLE_SKIP: &str = "fftw runtime unavailable";

/// The real-to-real cells this module claims on [`MpiFftPlan`].
#[derive(Clone, Copy)]
enum RealSame {
    Dct2,
    Dht,
}

impl RealSame {
    /// The claimed kind and whether the cell runs in place.
    fn cell(family: &str) -> Option<(Self, bool)> {
        match family {
            "dist_r2r_dct2_a2a" | "dist_r2r_dct2_p2p" => Some((Self::Dct2, false)),
            "dist_r2r_inplace_a2a" | "dist_r2r_inplace_p2p" => Some((Self::Dct2, true)),
            "dist_dht_a2a" | "dist_dht_p2p" => Some((Self::Dht, false)),
            "dist_dht_inplace_a2a" | "dist_dht_inplace_p2p" => Some((Self::Dht, true)),
            _ => None,
        }
    }

    /// The diagnostic label the legacy cell reports.
    fn label(self, in_place: bool) -> &'static str {
        match (self, in_place) {
            (Self::Dct2, false) => "dist_r2r_oop",
            (Self::Dct2, true) => "dist_r2r_inplace",
            (Self::Dht, false) => "dist_dht_oop",
            (Self::Dht, true) => "dist_dht_inplace",
        }
    }

    /// The forward oracle's per-axis kernel, as in `pbench/src/distributed.rs`.
    fn kernel(self) -> AxisKernel {
        match self {
            Self::Dct2 => AxisKernel::DctII,
            Self::Dht => AxisKernel::Dht,
        }
    }

    /// The tolerance scale the legacy cell reports.
    fn tolerance_scale(self, dims: [usize; 3]) -> usize {
        let vol = dims[0] * dims[1] * dims[2];
        match self {
            Self::Dct2 => vol * 8,
            Self::Dht => vol,
        }
    }

    /// Reciprocal of the logical DFT length product that the legacy paired inverse divides
    /// out: `2n` per axis for DCT-II, `n` per axis for DHT. `R2rnOptions` keeps
    /// `R2rNorm::None`, so both directions stay unscaled and the inverse step carries it.
    fn inverse_scale(self, dims: [usize; 3]) -> f64 {
        let dft = match self {
            Self::Dct2 => 2,
            Self::Dht => 1,
        };
        1.0 / ((dft * dims[0]) * (dft * dims[1]) * (dft * dims[2])) as f64
    }
}

/// Normalizes the inverse output inside the measured pair.
fn scale_real<R: BenchScalar>(values: &mut [R], scale: f64) {
    for value in values {
        *value = R::from_f64(R::to_f64(*value) * scale);
    }
}

fn real_same_plan<R>(
    kind: RealSame,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: ExtraShape,
    method: TransposeMethod,
) -> Result<MpiFftPlan<R, R, 3, 2>, String>
where
    R: FftReal + Equivalence,
{
    let input = Pencil::new_default(Arc::clone(topology), dims).map_err(|e| e.to_string())?;
    let plan = match kind {
        // The default options are DCT-II over all axes with `R2rNorm::None`.
        RealSame::Dct2 => MpiFftPlan::r2rn(input, extra, &R2rnOptions::default(), layout(method)),
        RealSame::Dht => MpiFftPlan::dhtn(input, extra, &DhtnOptions::default(), layout(method)),
    };
    plan.map_err(|e| e.to_string())
}

/// Requires the unified endpoints to match the legacy ones, outside every allocation window.
fn assert_same_real_same_route<R>(
    kind: RealSame,
    label: &str,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: &ExtraShape,
    method: TransposeMethod,
    unified: &MpiFftPlan<R, R, 3, 2>,
) -> Result<(), String>
where
    R: FftReal + Equivalence,
{
    let (input, output) = match kind {
        RealSame::Dct2 => {
            let legacy = R2rPlan::<R, 3, 2>::from_shape_with_method(
                Arc::clone(topology),
                dims,
                extra.clone(),
                [Some(R2rKind::DctII); 3],
                method,
            )
            .map_err(|e| e.to_string())?;
            (
                Arc::clone(legacy.input_pencil()),
                Arc::clone(legacy.output_pencil()),
            )
        }
        RealSame::Dht => {
            let legacy = DhtPlan::<R, 3, 2>::from_shape_with_method(
                Arc::clone(topology),
                dims,
                extra.clone(),
                method,
            )
            .map_err(|e| e.to_string())?;
            (
                Arc::clone(legacy.input_pencil()),
                Arc::clone(legacy.output_pencil()),
            )
        }
    };
    assert_same_route(
        label,
        (unified.input_pencil(), unified.output_pencil(), extra),
        (&input, &output, extra),
    )
}

fn real_same_oop<R>(
    kind: RealSame,
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: ExtraShape,
    method: TransposeMethod,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + Equivalence,
{
    let rank = world.rank() as usize;
    let label = kind.label(false);
    let vol = kind.tolerance_scale(dims);
    let scale = kind.inverse_scale(dims);
    {
        // Route calibration sits outside every allocation and timing window.
        let unified = real_same_plan::<R>(kind, topology, dims, extra.clone(), method)?;
        assert_same_real_same_route(kind, label, topology, dims, &extra, method, &unified)?;
    }

    struct State<R: FftReal> {
        plan: MpiFftPlan<R, R, 3, 2>,
        src: PencilArray<R, 3, 2>,
        mid: PencilArray<R, 3, 2>,
        dst: PencilArray<R, 3, 2>,
        ws: MpiFftWorkspace<R, 3, 2>,
        scale: f64,
    }
    let build = |seed_mid: bool,
                 _window: Option<&mut alloc_counter::PeakWindow>|
     -> Result<State<R>, String> {
        let plan = real_same_plan::<R>(kind, topology, dims, extra.clone(), method)?;
        let mut src =
            PencilArray::from_elem(Arc::clone(plan.input_pencil()), extra.clone(), R::zero_r())
                .map_err(|e| e.to_string())?;
        let mut mid =
            PencilArray::from_elem(Arc::clone(plan.output_pencil()), extra.clone(), R::zero_r())
                .map_err(|e| e.to_string())?;
        if seed_mid {
            seed_real_slice(rank, mid.as_mut_slice());
        } else {
            seed_real_slice(rank, src.as_mut_slice());
        }
        let dst =
            PencilArray::from_elem(Arc::clone(plan.input_pencil()), extra.clone(), R::zero_r())
                .map_err(|e| e.to_string())?;
        let ws = plan.allocate_workspace().map_err(|e| e.to_string())?;
        Ok(State {
            plan,
            src,
            mid,
            dst,
            ws,
            scale,
        })
    };

    let run = MpiFftRunOptions::default();
    dist_measure_oop(
        (world, mode),
        build,
        |w, s| {
            let (re, _) =
                compute_expected_mode_001_real(w, s.src.view(), dims, [kind.kernel(); 3])?;
            Ok(re)
        },
        |s| {
            s.plan
                .forward_into(&s.src, &mut s.mid, &mut s.ws, &run)
                .map(|_| ())
                .map_err(|e| e.to_string())
        },
        |w, s, want| assert_dist_mode_001_real(w, label, s.mid.view(), dims, want, vol),
        |s| {
            s.plan
                .inverse_into(&s.mid, &mut s.dst, &mut s.ws, &run)
                .map_err(|e| e.to_string())?;
            scale_real(s.dst.as_mut_slice(), s.scale);
            Ok(())
        },
        |w, s| {
            let n = s.dst.len();
            check_dist_real_fn(
                w,
                label,
                s.dst.as_slice(),
                n,
                |i| sample_rank_real(rank, i),
                vol,
            )
        },
    )
}

fn real_same_inplace<R>(
    kind: RealSame,
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: ExtraShape,
    method: TransposeMethod,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + Equivalence,
{
    let rank = world.rank() as usize;
    let label = kind.label(true);
    let vol = kind.tolerance_scale(dims);
    let scale = kind.inverse_scale(dims);
    {
        let unified = real_same_plan::<R>(kind, topology, dims, extra.clone(), method)?;
        assert_same_real_same_route(kind, label, topology, dims, &extra, method, &unified)?;
    }

    struct State<R: FftReal> {
        plan: MpiFftPlan<R, R, 3, 2>,
        arr: MpiFftInPlaceArray<R, 3, 2>,
        ws: MpiFftWorkspace<R, 3, 2>,
        scale: f64,
    }
    let run = MpiFftRunOptions::default();
    dist_measure_inplace(
        (world, mode),
        |_window: Option<&mut alloc_counter::PeakWindow>| {
            let plan = real_same_plan::<R>(kind, topology, dims, extra.clone(), method)?;
            let mut arr = plan.allocate_in_place().map_err(|e| e.to_string())?;
            {
                let mut v = arr.view_mut().map_err(|e| e.to_string())?;
                seed_real_slice(rank, v.as_mut_slice());
            }
            let ws = plan
                .allocate_in_place_workspace()
                .map_err(|e| e.to_string())?;
            Ok(State {
                plan,
                arr,
                ws,
                scale,
            })
        },
        |w, s| {
            let view = s.arr.view().map_err(|e| e.to_string())?;
            let (re, _) = compute_expected_mode_001_real(w, view, dims, [kind.kernel(); 3])?;
            Ok(re)
        },
        |s| {
            s.plan
                .forward_in_place(&mut s.arr, &mut s.ws, &run)
                .map(|_| ())
                .map_err(|e| e.to_string())
        },
        |w, s, want| {
            let view = s.arr.view().map_err(|e| e.to_string())?;
            assert_dist_mode_001_real(w, label, view, dims, want, vol)
        },
        |s| {
            s.plan
                .inverse_in_place(&mut s.arr, &mut s.ws, &run)
                .map_err(|e| e.to_string())?;
            let mut view = s.arr.view_mut().map_err(|e| e.to_string())?;
            scale_real(view.as_mut_slice(), s.scale);
            Ok(())
        },
        |w, s| {
            let view = s.arr.view().map_err(|e| e.to_string())?;
            let n = view.as_slice().len();
            check_dist_real_fn(
                w,
                label,
                view.as_slice(),
                n,
                |i| sample_rank_real(rank, i),
                vol,
            )
        },
    )
}
