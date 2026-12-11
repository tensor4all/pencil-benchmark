//! Candidate-only `MpiFftPlan` arms of the distributed cells whose dtype and shape match
//! an existing legacy workload.
//!
//! `run_distributed_cell` is the only caller. Every arm here keeps the legacy cell key,
//! seeding, oracles and measurement harness, so `T0` and the candidate differ in the FFT
//! provider alone. A cell that this module does not claim, and every `fftw` row, stays on
//! the legacy dispatch.

use std::sync::Arc;

use mpi::datatype::Equivalence;
use mpi::topology::{Communicator, SimpleCommunicator};
use num_complex::Complex;
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray};
use pencil_fft::{
    C2cPlan, C2rPlan, DistributedLayout, FftNorm, FftReal, FftnOptions, MpiFftInPlaceArray,
    MpiFftPlan, MpiFftRunOptions, MpiFftWorkspace, R2cPlan, TransposeMethod,
};
use tenferro_tensor::TensorScalar;

use super::{
    AxisKernel, DistCellSpec, assert_dist_mode_001_complex, check_analytic_3d_c2r_real,
    check_analytic_3d_hermitian_spec, check_dist_complex_fn, check_dist_real_fn,
    compute_expected_mode_001_complex, compute_expected_mode_001_real, dist_measure_inplace,
    dist_measure_oop, sample_rank_complex, sample_rank_real, seed_analytic_3d_hermitian,
    seed_complex_slice, seed_real_slice,
};
use crate::{BenchScalar, CellOutcome, Mode};

fn layout(method: TransposeMethod) -> DistributedLayout {
    DistributedLayout {
        transpose_method: method,
        ..DistributedLayout::default()
    }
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
) -> Result<MpiFftPlan<Complex<R>, Complex<R>, 3, 2>, String>
where
    R: FftReal,
    Complex<R>: Equivalence + TensorScalar,
{
    let input = Pencil::new_default(Arc::clone(topology), dims).map_err(|e| e.to_string())?;
    MpiFftPlan::fftn(
        input,
        extra.clone(),
        &FftnOptions::default(),
        layout(method),
    )
    .map_err(|e| e.to_string())
}

fn r2c_plan<R>(
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: &ExtraShape,
    method: TransposeMethod,
) -> Result<MpiFftPlan<R, Complex<R>, 3, 2>, String>
where
    R: FftReal + TensorScalar,
    Complex<R>: Equivalence + TensorScalar,
{
    let input = Pencil::new_default(Arc::clone(topology), dims).map_err(|e| e.to_string())?;
    // The real axis is listed last, so axis 0 is the reduction axis, as in `R2cPlan`.
    MpiFftPlan::rfftn(
        input,
        extra.clone(),
        &FftnOptions::default().axes(vec![1, 2, 0]),
        layout(method),
    )
    .map_err(|e| e.to_string())
}

fn c2r_plan<R>(
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: &ExtraShape,
    method: TransposeMethod,
) -> Result<MpiFftPlan<Complex<R>, R, 3, 2>, String>
where
    R: FftReal + TensorScalar,
    Complex<R>: Equivalence + TensorScalar,
{
    let complex_shape = [dims[0] / 2 + 1, dims[1], dims[2]];
    let input =
        Pencil::new_default(Arc::clone(topology), complex_shape).map_err(|e| e.to_string())?;
    // `Forward` leaves the complex-to-real direction unnormalized and normalizes the
    // real-to-complex direction, which is `C2rPlan`'s declared contract.
    MpiFftPlan::irfftn(
        input,
        extra.clone(),
        &FftnOptions::default()
            .axes(vec![1, 2, 0])
            .shape(Some(vec![dims[1], dims[2], dims[0]]))
            .norm(FftNorm::Forward),
        layout(method),
    )
    .map_err(|e| e.to_string())
}

/// Runs one claimed CPU FFT cell on [`MpiFftPlan`], or returns `None` when the cell stays
/// on the legacy dispatch.
pub(super) fn run_matched<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    spec: DistCellSpec<'_>,
) -> Result<Option<CellOutcome>, String>
where
    R: BenchScalar + FftReal + Equivalence + TensorScalar,
    Complex<R>: Equivalence + TensorScalar,
{
    if spec.row != "rustfft" {
        return Ok(None);
    }
    let dims = spec.shape.dims3()?;
    let extra = super::cell_extra(spec)?;
    let method = super::cell_method(spec.family);
    let outcome = match spec.family {
        "dist_c2c_a2a" | "dist_c2c_p2p" | "dist_c2c_rank9_a2a" | "dist_c2c_rank9_p2p" => {
            c2c_oop::<R>(world, topology, dims, extra, method, spec.mode)?
        }
        "dist_c2c_inplace_a2a"
        | "dist_c2c_inplace_p2p"
        | "dist_c2c_rank9_inplace_a2a"
        | "dist_c2c_rank9_inplace_p2p" => {
            c2c_inplace::<R>(world, topology, dims, extra, method, spec.mode)?
        }
        "dist_r2c_a2a" | "dist_r2c_p2p" => {
            r2c_oop::<R>(world, topology, dims, extra, method, spec.mode)?
        }
        "dist_c2r_a2a" | "dist_c2r_p2p" => {
            c2r_oop::<R>(world, topology, dims, extra, method, spec.mode)?
        }
        _ => return Ok(None),
    };
    Ok(Some(outcome))
}

fn c2c_oop<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: ExtraShape,
    method: TransposeMethod,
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
        let unified = c2c_plan::<R>(topology, dims, &extra, method)?;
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
    let build = |seed_mid: bool| -> Result<State<R>, String> {
        let plan = c2c_plan::<R>(topology, dims, &extra, method)?;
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
        let unified = c2c_plan::<R>(topology, dims, &extra, method)?;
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
        || {
            let plan = c2c_plan::<R>(topology, dims, &extra, method)?;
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
        let unified = r2c_plan::<R>(topology, dims, &extra, method)?;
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
    let build = |seed_mid: bool| -> Result<State<R>, String> {
        let plan = r2c_plan::<R>(topology, dims, &extra, method)?;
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
        let unified = c2r_plan::<R>(topology, dims, &extra, method)?;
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
    let build = |seed_real_for_inv: bool| -> Result<State<R>, String> {
        let plan = c2r_plan::<R>(topology, dims, &extra, method)?;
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
