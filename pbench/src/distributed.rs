//! MPI-distributed 3D pencil FFT verification, timing, and across-rank gate metrics.

use std::f64::consts::{PI, TAU};
use std::sync::Arc;
use std::time::{Duration, Instant};

use mpi::collective::{CommunicatorCollectives, Root, SystemOperation};
use mpi::datatype::Equivalence;
use mpi::topology::{Communicator, SimpleCommunicator};
use num_complex::Complex;
use pencil_array::{
    AllToAllvTransposePlan, ExtraShape, LocalTransposePlan, ManyPencilArray, MpiTopology, Pencil,
    PencilArray, PencilArrayView, PointToPointTransposePlan, TransposeWorkspace,
};
#[cfg(not(measured_e2))]
use pencil_fft::{
    AxisR2rKind, AxisSelection, AxisTransform, C2cInPlaceArray, C2cInPlaceWorkspace,
    C2cOutOfPlaceWorkspace, C2cPlan, C2rPlan, C2rWorkspace, DhtPlan, DistributedLayout,
    MixedC2cInPlaceArray, MixedC2cInPlaceWorkspace, MixedC2cPlan, MixedC2cWorkspace, MixedR2cPlan,
    MixedR2cWorkspace, PlanOptions, R2cPlan, R2cWorkspace, R2rInPlaceArray, R2rInPlaceWorkspace,
    R2rKind, R2rPlan, R2rScalar, R2rWorkspace, StageGeometry,
};
use pencil_fft::{FftReal, TransposeMethod};

use crate::alloc_counter;
use crate::{BenchScalar, CellOutcome, CpuEnginePeakWindows, GateMetrics, Mode, ShapeSpec};

#[cfg(measured_e2)]
mod route;
#[cfg(measured_tenferro)]
mod unified;

fn process_grid_2d(size: usize) -> [usize; 2] {
    let mut p0 = 1;
    let mut d = 1;
    while d * d <= size {
        if size.is_multiple_of(d) {
            p0 = d;
        }
        d += 1;
    }
    [p0, size / p0]
}

fn allreduce_max_f64(world: &SimpleCommunicator, local: f64) -> f64 {
    let mut global = 0.0_f64;
    world.all_reduce_into(&local, &mut global, SystemOperation::max());
    global
}

fn allreduce_max_u64(world: &SimpleCommunicator, local: u64) -> u64 {
    let mut global = 0_u64;
    world.all_reduce_into(&local, &mut global, SystemOperation::max());
    global
}

fn allreduce_sum_f64(world: &SimpleCommunicator, local: f64) -> f64 {
    let mut global = 0.0_f64;
    world.all_reduce_into(&local, &mut global, SystemOperation::sum());
    global
}

fn gather_ranks_u64(world: &SimpleCommunicator, local: u64) -> Vec<usize> {
    let size = world.size() as usize;
    if world.rank() == 0 {
        let mut out = vec![0_u64; size];
        world
            .process_at_rank(0)
            .gather_into_root(&local, out.as_mut_slice());
        out.into_iter().map(|v| v as usize).collect()
    } else {
        world.process_at_rank(0).gather_into(&local);
        Vec::new()
    }
}

/// Rank-ordered empty-`CpuEngine` footprint of one gate window, or `None` when the window
/// built no engine. Every rank must agree on that presence, and the gather runs only when it
/// is present.
fn gather_engine_peaks(
    world: &SimpleCommunicator,
    local: Option<alloc_counter::CpuEnginePeak>,
) -> Result<Option<Vec<alloc_counter::CpuEnginePeak>>, String> {
    let present = u64::from(local.is_some());
    let mut min_present = present;
    let mut max_present = present;
    world.all_reduce_into(&present, &mut min_present, SystemOperation::min());
    world.all_reduce_into(&present, &mut max_present, SystemOperation::max());
    if min_present != max_present {
        return Err(
            "cpu_engine_peak_windows presence differs across MPI ranks for one gate window"
                .to_string(),
        );
    }
    let Some(local) = local else {
        return Ok(None);
    };
    const WORDS: usize = 5;
    let send = [
        local.constructor_peak_bytes as u64,
        local.constructor_retained_bytes as u64,
        local.after_constructor_peak_bytes as u64,
        local.before_plan_ready_peak_bytes as u64,
        local.fftw_install_retained_bytes as u64,
    ];
    let root = world.process_at_rank(0);
    let peaks = if world.rank() == 0 {
        let mut recv = vec![0_u64; WORDS * world.size() as usize];
        root.gather_into_root(&send[..], &mut recv[..]);
        recv.as_chunks::<WORDS>()
            .0
            .iter()
            .map(|w| alloc_counter::CpuEnginePeak {
                constructor_peak_bytes: w[0] as usize,
                constructor_retained_bytes: w[1] as usize,
                after_constructor_peak_bytes: w[2] as usize,
                before_plan_ready_peak_bytes: w[3] as usize,
                fftw_install_retained_bytes: w[4] as usize,
            })
            .collect()
    } else {
        root.gather_into(&send[..]);
        Vec::new()
    };
    Ok(Some(peaks))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EdgeScalar {
    Real,
    Complex,
}

#[derive(Clone)]
struct TypedEdge {
    from: Arc<Pencil<3, 2>>,
    to: Arc<Pencil<3, 2>>,
    scalar: EdgeScalar,
}

fn push_non_identity_edge(
    out: &mut Vec<TypedEdge>,
    from: &Arc<Pencil<3, 2>>,
    to: &Arc<Pencil<3, 2>>,
    scalar: EdgeScalar,
) {
    if from.global_shape() == to.global_shape() && !from.same_layout(to.as_ref()) {
        out.push(TypedEdge {
            from: Arc::clone(from),
            to: Arc::clone(to),
            scalar,
        });
    }
}

#[cfg(not(measured_e2))]
fn build_uniform_edges(
    input: &Arc<Pencil<3, 2>>,
    stages: &[StageGeometry<3, 2>],
    output: &Arc<Pencil<3, 2>>,
    scalar: EdgeScalar,
) -> Vec<TypedEdge> {
    let mut edges = Vec::new();
    let mut cur = input;
    for st in stages {
        push_non_identity_edge(&mut edges, cur, &st.source, scalar);
        push_non_identity_edge(&mut edges, &st.source, &st.output, scalar);
        cur = &st.output;
    }
    push_non_identity_edge(&mut edges, cur, output, scalar);
    edges
}

#[cfg(not(measured_e2))]
fn build_r2c_edges(
    input: &Arc<Pencil<3, 2>>,
    stages: &[StageGeometry<3, 2>],
    output: &Arc<Pencil<3, 2>>,
) -> Vec<TypedEdge> {
    let mut edges = Vec::new();
    if let Some((first, tail)) = stages.split_first() {
        push_non_identity_edge(&mut edges, input, &first.source, EdgeScalar::Real);
        let mut cur = &first.output;
        for st in tail {
            push_non_identity_edge(&mut edges, cur, &st.source, EdgeScalar::Complex);
            push_non_identity_edge(&mut edges, &st.source, &st.output, EdgeScalar::Complex);
            cur = &st.output;
        }
        push_non_identity_edge(&mut edges, cur, output, EdgeScalar::Complex);
    }
    edges
}

#[cfg(not(measured_e2))]
fn build_c2r_edges(
    input: &Arc<Pencil<3, 2>>,
    stages: &[StageGeometry<3, 2>],
    output: &Arc<Pencil<3, 2>>,
) -> Vec<TypedEdge> {
    let mut edges = Vec::new();
    if let Some((last, head)) = stages.split_last() {
        let mut cur = input;
        for st in head {
            push_non_identity_edge(&mut edges, cur, &st.source, EdgeScalar::Complex);
            push_non_identity_edge(&mut edges, &st.source, &st.output, EdgeScalar::Complex);
            cur = &st.output;
        }
        push_non_identity_edge(&mut edges, cur, &last.source, EdgeScalar::Complex);
        push_non_identity_edge(&mut edges, &last.output, output, EdgeScalar::Real);
    }
    edges
}

fn measure_in_place_domain_allocs<E: Equivalence + Copy>(
    world: &SimpleCommunicator,
    edges: &[(&Arc<Pencil<3, 2>>, &Arc<Pencil<3, 2>>)],
    extra: &ExtraShape,
    method: TransposeMethod,
    zero: E,
) -> Result<usize, String> {
    enum InPlaceStep {
        Local(LocalTransposePlan<3, 2>),
        A2a(AllToAllvTransposePlan<3, 2>),
        P2p(PointToPointTransposePlan<3, 2>),
    }
    if edges.is_empty() {
        return Ok(0);
    }
    let mut registry: Vec<Arc<Pencil<3, 2>>> = Vec::new();
    let mut push_reg = |p: &Arc<Pencil<3, 2>>| {
        if !registry.iter().any(|r| r.same_layout(p.as_ref())) {
            registry.push(Arc::clone(p));
        }
    };
    let mut max_send = 0_usize;
    let mut max_recv = 0_usize;
    let extra_elems = extra.element_count();
    let mut steps = Vec::with_capacity(edges.len());
    for &(p_from, p_to) in edges {
        push_reg(p_from);
        push_reg(p_to);
        let step = if p_from.same_distribution(p_to.as_ref()) {
            max_send = max_send.max(p_from.local_len().saturating_mul(extra_elems));
            InPlaceStep::Local(
                LocalTransposePlan::new(Arc::clone(p_from), Arc::clone(p_to))
                    .map_err(|e| e.to_string())?,
            )
        } else if method == TransposeMethod::PointToPoint {
            let pp = PointToPointTransposePlan::new(Arc::clone(p_from), Arc::clone(p_to))
                .map_err(|e| e.to_string())?;
            let req = pp
                .workspace_requirements(extra)
                .map_err(|e| e.to_string())?;
            max_send = max_send.max(req.send_len);
            max_recv = max_recv.max(req.receive_len);
            InPlaceStep::P2p(pp)
        } else {
            let ap = AllToAllvTransposePlan::new(Arc::clone(p_from), Arc::clone(p_to))
                .map_err(|e| e.to_string())?;
            let req = ap
                .workspace_requirements(extra)
                .map_err(|e| e.to_string())?;
            max_send = max_send.max(req.send_len);
            max_recv = max_recv.max(req.receive_len);
            InPlaceStep::A2a(ap)
        };
        steps.push((Arc::clone(p_from), step));
    }

    let mut many =
        ManyPencilArray::from_elem(registry, 0, extra.clone(), zero).map_err(|e| e.to_string())?;
    let mut ws = TransposeWorkspace::<E>::from_vecs(vec![zero; max_send], vec![zero; max_recv]);

    world.barrier();
    for (p_from, step) in &steps {
        if !many
            .active_pencil()
            .is_ok_and(|a| a.same_layout(p_from.as_ref()))
        {
            many.overwrite_with(p_from.as_ref(), |mut v| {
                v.as_mut_slice().fill(zero);
                Ok::<(), ()>(())
            })
            .map_err(|e| format!("{e:?}"))?;
        }
        match step {
            InPlaceStep::Local(p) => p
                .execute_in_place_with_transpose_workspace(&mut many, &mut ws)
                .map_err(|e| e.to_string())?,
            InPlaceStep::A2a(p) => p
                .execute_in_place(&mut many, &mut ws)
                .map_err(|e| e.to_string())?,
            InPlaceStep::P2p(p) => p
                .execute_in_place(&mut many, &mut ws)
                .map_err(|e| e.to_string())?,
        }
    }

    world.barrier();
    let mut total_allocs = 0_usize;
    for (p_from, step) in &steps {
        if !many
            .active_pencil()
            .is_ok_and(|a| a.same_layout(p_from.as_ref()))
        {
            many.overwrite_with(p_from.as_ref(), |mut v| {
                v.as_mut_slice().fill(zero);
                Ok::<(), ()>(())
            })
            .map_err(|e| format!("{e:?}"))?;
        }
        let pre = alloc_counter::snapshot();
        match step {
            InPlaceStep::Local(p) => p
                .execute_in_place_with_transpose_workspace(&mut many, &mut ws)
                .map_err(|e| e.to_string())?,
            InPlaceStep::A2a(p) => p
                .execute_in_place(&mut many, &mut ws)
                .map_err(|e| e.to_string())?,
            InPlaceStep::P2p(p) => p
                .execute_in_place(&mut many, &mut ws)
                .map_err(|e| e.to_string())?,
        }
        let post = alloc_counter::snapshot();
        total_allocs += post.alloc_calls.saturating_sub(pre.alloc_calls);
    }
    Ok(total_allocs)
}

fn measure_typed_edges_by_rank<R>(
    world: &SimpleCommunicator,
    edges: &[TypedEdge],
    extra: &ExtraShape,
    method: TransposeMethod,
) -> Result<Vec<usize>, String>
where
    R: BenchScalar + Equivalence,
    Complex<R>: Equivalence,
{
    let real_pairs: Vec<(&Arc<Pencil<3, 2>>, &Arc<Pencil<3, 2>>)> = edges
        .iter()
        .filter(|e| e.scalar == EdgeScalar::Real)
        .map(|e| (&e.from, &e.to))
        .collect();
    let complex_pairs: Vec<(&Arc<Pencil<3, 2>>, &Arc<Pencil<3, 2>>)> = edges
        .iter()
        .filter(|e| e.scalar == EdgeScalar::Complex)
        .map(|e| (&e.from, &e.to))
        .collect();
    let r_allocs = measure_in_place_domain_allocs(world, &real_pairs, extra, method, R::zero_r())?;
    let c_allocs =
        measure_in_place_domain_allocs(world, &complex_pairs, extra, method, R::zero_c())?;
    Ok(gather_ranks_u64(world, (r_allocs + c_allocs) as u64))
}

#[cfg(not(measured_e2))]
fn measure_route_transport_allocs<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: &ExtraShape,
    method: TransposeMethod,
    use_fftw: bool,
    family: &str,
) -> Result<(Vec<usize>, Vec<usize>), String>
where
    R: BenchScalar + FftReal + Equivalence,
    Complex<R>: Equivalence,
{
    let fwd_edges = if family.contains("_c2r_") {
        let complex_shape = [dims[0] / 2 + 1, dims[1], dims[2]];
        let base = C2rPlan::<R, 3, 2>::from_shape_with_selection_and_layout(
            Arc::clone(topology),
            complex_shape,
            dims[0],
            extra.clone(),
            AxisSelection::all(),
            DistributedLayout {
                transpose_method: method,
                ..DistributedLayout::default()
            },
        )
        .map_err(|e| e.to_string())?;
        let p = if use_fftw {
            base.with_fftw(PlanOptions::default())
                .map_err(|e| e.to_string())?
        } else {
            base
        };
        build_c2r_edges(p.input_pencil(), &p.stage_geometry(), p.output_pencil())
    } else if family.contains("_r2c_") {
        let base = R2cPlan::<R, 3, 2>::from_shape_with_method(
            Arc::clone(topology),
            dims,
            extra.clone(),
            method,
        )
        .map_err(|e| e.to_string())?;
        let p = if use_fftw {
            base.with_fftw(PlanOptions::default())
                .map_err(|e| e.to_string())?
        } else {
            base
        };
        build_r2c_edges(p.input_pencil(), &p.stage_geometry(), p.output_pencil())
    } else {
        let base = C2cPlan::<R, 3, 2>::from_shape_with_method(
            Arc::clone(topology),
            dims,
            extra.clone(),
            method,
        )
        .map_err(|e| e.to_string())?;
        let p = if use_fftw {
            base.with_fftw(PlanOptions::default())
                .map_err(|e| e.to_string())?
        } else {
            base
        };
        let scalar = if (family.contains("_r2r_") || family.contains("_dht_"))
            && !family.contains("_mixed_")
        {
            EdgeScalar::Real
        } else {
            EdgeScalar::Complex
        };
        build_uniform_edges(
            p.input_pencil(),
            &p.stage_geometry(),
            p.output_pencil(),
            scalar,
        )
    };
    measure_typed_route_by_rank::<R>(world, &fwd_edges, extra, method)
}

fn measure_typed_route_by_rank<R>(
    world: &SimpleCommunicator,
    fwd_edges: &[TypedEdge],
    extra: &ExtraShape,
    method: TransposeMethod,
) -> Result<(Vec<usize>, Vec<usize>), String>
where
    R: BenchScalar + Equivalence,
    Complex<R>: Equivalence,
{
    let inv_edges: Vec<_> = fwd_edges
        .iter()
        .rev()
        .map(|edge| TypedEdge {
            from: Arc::clone(&edge.to),
            to: Arc::clone(&edge.from),
            scalar: edge.scalar,
        })
        .collect();
    let tfwd = measure_typed_edges_by_rank::<R>(world, fwd_edges, extra, method)?;
    let tinv = measure_typed_edges_by_rank::<R>(world, &inv_edges, extra, method)?;
    Ok((tfwd, tinv))
}

#[derive(Clone, Copy)]
pub struct DistCellSpec<'a> {
    pub fftw_ok: bool,
    pub family: &'a str,
    pub row: &'a str,
    pub shape: ShapeSpec,
    pub batch: usize,
    pub mode: Mode,
}

fn cell_extra(spec: DistCellSpec<'_>) -> Result<ExtraShape, String> {
    if spec.family.contains("rank9") {
        ExtraShape::new([spec.batch, 1, 1, 1, 1, 1]).map_err(|e| e.to_string())
    } else {
        ExtraShape::new([spec.batch]).map_err(|e| e.to_string())
    }
}

fn cell_method(family: &str) -> TransposeMethod {
    if family.ends_with("_p2p") {
        TransposeMethod::PointToPoint
    } else {
        TransposeMethod::AllToAllv
    }
}

/// Charges the gate cell for its transport allocation windows, which stay outside the FFT
/// engine under test.
///
/// `use_fftw` only builds the route's layout helper, so it names the legacy plan shape the
/// transport edges come from. A cell that runs on the unified engine passes `false`: its
/// payload types and layouts are the same, and building a legacy native plan beside a
/// unified native plan in one process is what `E0`/`E1` forbid.
#[cfg(not(measured_e2))]
fn with_transport_allocs<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    spec: DistCellSpec<'_>,
    use_fftw: bool,
    outcome: CellOutcome,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + Equivalence,
    Complex<R>: Equivalence,
{
    let mut outcome = outcome;
    if let CellOutcome::Gates(ref mut g) = outcome {
        let (tfwd, tinv) = measure_route_transport_allocs::<R>(
            world,
            topology,
            spec.shape.dims3()?,
            &cell_extra(spec)?,
            cell_method(spec.family),
            use_fftw,
            spec.family,
        )?;
        g.transport_fwd_by_rank = tfwd;
        g.transport_inv_by_rank = tinv;
    }
    Ok(outcome)
}

#[cfg(not(measured_e2))]
fn run_legacy_distributed_cell<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    spec: DistCellSpec<'_>,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + R2rScalar<Real = R> + Equivalence,
    Complex<R>: Equivalence,
{
    let DistCellSpec {
        fftw_ok,
        family,
        row,
        shape,
        batch,
        mode,
    } = spec;
    let use_fftw = match row {
        "rustfft" => false,
        "fftw" => true,
        other => return Err(format!("unknown engine row {other:?}")),
    };
    if use_fftw && !fftw_ok {
        return Ok(CellOutcome::Skipped("fftw runtime unavailable".to_string()));
    }

    let dims = shape.dims3()?;
    let extra = if family.contains("rank9") {
        ExtraShape::new([batch, 1, 1, 1, 1, 1]).map_err(|e| e.to_string())?
    } else {
        ExtraShape::new([batch]).map_err(|e| e.to_string())?
    };

    let method = if family.ends_with("_p2p") {
        TransposeMethod::PointToPoint
    } else {
        TransposeMethod::AllToAllv
    };

    let outcome = match family {
        "dist_c2c_a2a" | "dist_c2c_p2p" | "dist_c2c_rank9_a2a" | "dist_c2c_rank9_p2p" => {
            eval_dist_c2c_oop::<R>(world, topology, dims, extra, method, use_fftw, mode)
        }
        "dist_c2c_inplace_a2a"
        | "dist_c2c_inplace_p2p"
        | "dist_c2c_rank9_inplace_a2a"
        | "dist_c2c_rank9_inplace_p2p" => {
            eval_dist_c2c_inplace::<R>(world, topology, dims, extra, method, use_fftw, mode)
        }
        "dist_r2c_a2a" | "dist_r2c_p2p" => {
            eval_dist_r2c_oop::<R>(world, topology, dims, extra, method, use_fftw, mode)
        }
        "dist_c2r_a2a" | "dist_c2r_p2p" => {
            eval_dist_c2r_oop::<R>(world, topology, dims, extra, method, use_fftw, mode)
        }
        "dist_r2r_dct2_a2a" | "dist_r2r_dct2_p2p" => {
            eval_dist_r2r_oop::<R>(world, topology, dims, extra, method, use_fftw, mode)
        }
        "dist_r2r_inplace_a2a" | "dist_r2r_inplace_p2p" => {
            eval_dist_r2r_inplace::<R>(world, topology, dims, extra, method, use_fftw, mode)
        }
        "dist_dht_a2a" | "dist_dht_p2p" => {
            eval_dist_dht_oop::<R>(world, topology, dims, extra, method, use_fftw, mode)
        }
        "dist_dht_inplace_a2a" | "dist_dht_inplace_p2p" => {
            eval_dist_dht_inplace::<R>(world, topology, dims, extra, method, use_fftw, mode)
        }
        "dist_mixed_c2c_r2r_a2a" | "dist_mixed_c2c_r2r_p2p" => {
            eval_dist_mixed_c2c_oop::<R>(world, topology, dims, extra, method, use_fftw, mode)
        }
        "dist_mixed_c2c_r2r_inplace_a2a" | "dist_mixed_c2c_r2r_inplace_p2p" => {
            eval_dist_mixed_c2c_inplace::<R>(world, topology, dims, extra, method, use_fftw, mode)
        }
        "dist_mixed_r2c_r2r_a2a" | "dist_mixed_r2c_r2r_p2p" => {
            eval_dist_mixed_r2c_oop::<R>(world, topology, dims, extra, method, use_fftw, mode)
        }
        other => Err(format!("unknown distributed family {other:?}")),
    }?;

    with_transport_allocs::<R>(world, topology, spec, spec.row == "fftw", outcome)
}

#[cfg(not(measured_tenferro))]
pub fn run_distributed_cell<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    spec: DistCellSpec<'_>,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + R2rScalar<Real = R> + Equivalence,
    Complex<R>: Equivalence,
{
    run_legacy_distributed_cell::<R>(world, topology, spec)
}

#[cfg(measured_tenferro)]
pub fn run_distributed_cell<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    spec: DistCellSpec<'_>,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + Equivalence + tenferro_tensor::TensorScalar,
    Complex<R>: Equivalence + tenferro_tensor::TensorScalar,
{
    match unified::run_matched::<R>(world, topology, spec)? {
        #[cfg(not(measured_e2))]
        Some(outcome) => with_transport_allocs::<R>(world, topology, spec, false, outcome),
        #[cfg(not(measured_e2))]
        None => run_legacy_distributed_cell::<R>(world, topology, spec),
        #[cfg(measured_e2)]
        Some(outcome) => Ok(outcome),
        #[cfg(measured_e2)]
        None if MIXED_RETIRED.contains(&spec.family) => Ok(CellOutcome::Skipped(
            "no unified mixed FFT plan exists in E2".into(),
        )),
        #[cfg(measured_e2)]
        None => Err(format!("unknown distributed family {:?}", spec.family)),
    }
}

#[cfg(measured_e2)]
const MIXED_RETIRED: [&str; 6] = [
    "dist_mixed_c2c_r2r_a2a",
    "dist_mixed_c2c_r2r_p2p",
    "dist_mixed_c2c_r2r_inplace_a2a",
    "dist_mixed_c2c_r2r_inplace_p2p",
    "dist_mixed_r2c_r2r_a2a",
    "dist_mixed_r2c_r2r_p2p",
];

/// Whether this build can run the `fftw` row, agreed by the caller across ranks.
///
/// `T0` asks the legacy local plans, which is the provider its native cells build. The
/// candidate asks tenferro, which threads the same provider into every unified plan, and
/// must not reach the legacy caller because that caller builds a legacy native plan.
#[cfg(not(measured_tenferro))]
pub fn fftw_available() -> bool {
    crate::local::fftw_available()
}

/// The tenferro provider probe: loading it creates no plan.
#[cfg(measured_tenferro)]
pub fn fftw_available() -> bool {
    pencil_fft::Fftw::load(
        pencil_fft::FftwPlanning::Estimate,
        std::num::NonZeroUsize::MIN,
    )
    .is_ok()
}

/// Rejects a distributed family list whose `fftw` row would put a legacy native plan and a
/// unified native plan in one process.
///
/// `pbench-launch` runs those two routes in separate MPI child processes instead, so this
/// only fires on a hand-written `mpiexec pbench` invocation, and it fires before anything
/// loads the provider. `E2` keeps no legacy native family, so it has nothing to split.
#[cfg(all(measured_tenferro, not(measured_e2)))]
pub fn reject_mixed_native_split(families: &[String], rows: &[String]) -> Result<(), String> {
    if !rows.iter().any(|row| row == "fftw") {
        return Ok(());
    }
    // `pbench-launch`'s grouping: the legacy mixed families and everything else.
    let (legacy, unified): (Vec<&String>, Vec<&String>) = families
        .iter()
        .partition(|family| legacy_native_family(family));
    if legacy.is_empty() || unified.is_empty() {
        return Ok(());
    }
    Err(format!(
        "--rows fftw over {legacy:?} and {unified:?} would plan legacy and unified native \
         FFTW in one MPI process; run the two groups as separate launches"
    ))
}

/// The families `pbench-launch` keeps on the legacy native route.
#[cfg(all(measured_tenferro, not(measured_e2)))]
fn legacy_native_family(family: &str) -> bool {
    family.starts_with("dist_mixed_")
}

pub fn make_topology_2d(
    world: &SimpleCommunicator,
    expected_ranks: usize,
) -> Result<Arc<MpiTopology<2>>, String> {
    let actual = world.size() as usize;
    if actual != expected_ranks {
        return Err(format!(
            "MPI world size {actual} does not match requested --threads {expected_ranks}"
        ));
    }
    let grid = process_grid_2d(actual);
    MpiTopology::<2>::new(world, grid).map_err(|e| e.to_string())
}

#[derive(Clone, Copy)]
enum AxisKernel {
    Fft,
    DctII,
    Dht,
}

impl AxisKernel {
    fn basis(self, n: usize, k: usize, g: usize) -> (f64, f64) {
        match self {
            Self::Fft => {
                let theta = TAU * (g as f64) * (k as f64) / (n as f64);
                (theta.cos(), -theta.sin())
            }
            Self::DctII => (
                2.0 * (PI * ((g as f64) + 0.5) * (k as f64) / (n as f64)).cos(),
                0.0,
            ),
            Self::Dht => {
                let theta = TAU * (g as f64) * (k as f64) / (n as f64);
                (theta.cos() + theta.sin(), 0.0)
            }
        }
    }
}

fn mul_c(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn target_mode_3d(dims: [usize; 3]) -> [usize; 3] {
    crate::local::asymmetric_mode_3d(dims)
}

fn compute_expected_mode_001_complex<R: BenchScalar>(
    world: &SimpleCommunicator,
    view: PencilArrayView<'_, Complex<R>, 3, 2>,
    dims: [usize; 3],
    kernels: [AxisKernel; 3],
) -> Result<(f64, f64), String> {
    let [k0, k1, k2] = target_mode_3d(dims);
    let zeros = vec![0_usize; view.extra_shape().dimensions().len()];
    let ranges = view.pencil().local_ranges();
    let mut local_re = 0.0_f64;
    let mut local_im = 0.0_f64;
    for g0 in ranges[0].clone() {
        let w0 = kernels[0].basis(dims[0], k0, g0);
        for g1 in ranges[1].clone() {
            let w01 = mul_c(w0, kernels[1].basis(dims[1], k1, g1));
            for g2 in ranges[2].clone() {
                let w = mul_c(w01, kernels[2].basis(dims[2], k2, g2));
                let v = view
                    .get_global(&zeros, [g0, g1, g2])
                    .ok_or("missing owned global index in compute_expected_mode_001_complex")?;
                let vc = (R::to_f64(v.re), R::to_f64(v.im));
                let prod = mul_c(vc, w);
                local_re += prod.0;
                local_im += prod.1;
            }
        }
    }
    Ok((
        allreduce_sum_f64(world, local_re),
        allreduce_sum_f64(world, local_im),
    ))
}

fn compute_expected_mode_001_real<R: BenchScalar>(
    world: &SimpleCommunicator,
    view: PencilArrayView<'_, R, 3, 2>,
    dims: [usize; 3],
    kernels: [AxisKernel; 3],
) -> Result<(f64, f64), String> {
    let [k0, k1, k2] = target_mode_3d(dims);
    let zeros = vec![0_usize; view.extra_shape().dimensions().len()];
    let ranges = view.pencil().local_ranges();
    let mut local_re = 0.0_f64;
    let mut local_im = 0.0_f64;
    for g0 in ranges[0].clone() {
        let w0 = kernels[0].basis(dims[0], k0, g0);
        for g1 in ranges[1].clone() {
            let w01 = mul_c(w0, kernels[1].basis(dims[1], k1, g1));
            for g2 in ranges[2].clone() {
                let w = mul_c(w01, kernels[2].basis(dims[2], k2, g2));
                let v = view
                    .get_global(&zeros, [g0, g1, g2])
                    .ok_or("missing owned global index in compute_expected_mode_001_real")?;
                let vr = R::to_f64(*v);
                local_re += vr * w.0;
                local_im += vr * w.1;
            }
        }
    }
    Ok((
        allreduce_sum_f64(world, local_re),
        allreduce_sum_f64(world, local_im),
    ))
}

fn assert_dist_mode_001_complex<R: BenchScalar>(
    world: &SimpleCommunicator,
    label: &str,
    out_view: PencilArrayView<'_, Complex<R>, 3, 2>,
    dims: [usize; 3],
    want: (f64, f64),
    scale: usize,
) -> Result<(), String> {
    let [k0, k1, k2] = target_mode_3d(dims);
    let zeros = vec![0_usize; out_view.extra_shape().dimensions().len()];
    let mut local_owners = 0_u64;
    let mut local_err = 0.0_f64;
    if let Some(got) = out_view.get_global(&zeros, [k0, k1, k2]) {
        local_owners = 1;
        let (gr, gi) = (R::to_f64(got.re), R::to_f64(got.im));
        if !gr.is_finite() || !gi.is_finite() {
            local_err = f64::INFINITY;
        } else {
            local_err = (gr - want.0).abs().max((gi - want.1).abs());
        }
    }
    let mut owners = 0_u64;
    world.all_reduce_into(&local_owners, &mut owners, SystemOperation::sum());
    let max_err = allreduce_max_f64(world, local_err);
    let limit = R::mode_tol() * (1.0 + scale as f64).sqrt() * (1.0 + want.0.abs() + want.1.abs());
    if owners != 1 || !max_err.is_finite() || max_err > limit {
        return Err(format!(
            "MISMATCH {label} forward mode ({k0},{k1},{k2}): owners={owners} err={max_err:e} limit={limit:e}"
        ));
    }
    Ok(())
}

fn assert_dist_mode_001_real<R: BenchScalar>(
    world: &SimpleCommunicator,
    label: &str,
    out_view: PencilArrayView<'_, R, 3, 2>,
    dims: [usize; 3],
    want: f64,
    scale: usize,
) -> Result<(), String> {
    let [k0, k1, k2] = target_mode_3d(dims);
    let zeros = vec![0_usize; out_view.extra_shape().dimensions().len()];
    let mut local_owners = 0_u64;
    let mut local_err = 0.0_f64;
    if let Some(got) = out_view.get_global(&zeros, [k0, k1, k2]) {
        local_owners = 1;
        let gr = R::to_f64(*got);
        if !gr.is_finite() {
            local_err = f64::INFINITY;
        } else {
            local_err = (gr - want).abs();
        }
    }
    let mut owners = 0_u64;
    world.all_reduce_into(&local_owners, &mut owners, SystemOperation::sum());
    let max_err = allreduce_max_f64(world, local_err);
    let limit = R::mode_tol() * (1.0 + scale as f64).sqrt() * (1.0 + want.abs());
    if owners != 1 || !max_err.is_finite() || max_err > limit {
        return Err(format!(
            "MISMATCH {label} forward mode ({k0},{k1},{k2}): owners={owners} err={max_err:e} limit={limit:e}"
        ));
    }
    Ok(())
}

fn dist_timed_loop<P>(
    world: &SimpleCommunicator,
    prime_ms: u64,
    reps: usize,
    state: &mut P,
    mut step_fwd: impl FnMut(&mut P) -> Result<(), String>,
    mut step_inv: impl FnMut(&mut P) -> Result<(), String>,
) -> Result<Vec<f64>, String> {
    // Rank 0 broadcasts continuation flag so every rank executes the exact same number of
    // collective priming iterations regardless of per-rank clock skew.
    world.barrier();
    let prime_start = Instant::now();
    loop {
        step_fwd(state)?;
        step_inv(state)?;
        let mut keep_going = u8::from(prime_start.elapsed() < Duration::from_millis(prime_ms));
        world.process_at_rank(0).broadcast_into(&mut keep_going);
        if keep_going == 0 {
            break;
        }
    }
    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        world.barrier();
        let t0 = Instant::now();
        step_fwd(state)?;
        step_inv(state)?;
        let max_ms = allreduce_max_f64(world, t0.elapsed().as_secs_f64() * 1e3);
        samples.push(max_ms);
    }
    Ok(samples)
}

fn dist_measure_oop<P, V>(
    (world, mode): (&SimpleCommunicator, Mode),
    build: impl Fn(bool, Option<&mut alloc_counter::PeakWindow>) -> Result<P, String>,
    prep_verify: impl FnOnce(&SimpleCommunicator, &P) -> Result<V, String>,
    mut step_fwd: impl FnMut(&mut P) -> Result<(), String>,
    verify_fwd: impl FnOnce(&SimpleCommunicator, &P, V) -> Result<(), String>,
    mut step_inv: impl FnMut(&mut P) -> Result<(), String>,
    verify_roundtrip: impl FnOnce(&SimpleCommunicator, &P) -> Result<(), String>,
) -> Result<CellOutcome, String> {
    match mode {
        Mode::Gates => {
            world.barrier();
            let mut win1 = alloc_counter::PeakWindow::start();
            let t_plan = Instant::now();
            let mut st_fwd = build(false, Some(&mut win1))?;
            let plan_ms = allreduce_max_f64(world, t_plan.elapsed().as_secs_f64() * 1e3);

            world.barrier();
            let pre_f1 = alloc_counter::snapshot();
            let t_first = Instant::now();
            step_fwd(&mut st_fwd)?;
            let first_exec_ms = allreduce_max_f64(world, t_first.elapsed().as_secs_f64() * 1e3);
            let post_f1 = alloc_counter::snapshot();

            world.barrier();
            let pre_pfi1 = alloc_counter::snapshot();
            step_inv(&mut st_fwd)?;
            let post_pfi1 = alloc_counter::snapshot();

            world.barrier();
            let pre_f2 = alloc_counter::snapshot();
            step_fwd(&mut st_fwd)?;
            let post_f2 = alloc_counter::snapshot();

            world.barrier();
            let pre_i2_w1 = alloc_counter::snapshot();
            step_inv(&mut st_fwd)?;
            let post_win1 = alloc_counter::snapshot();

            let peak_win1 = win1.finish(post_win1);
            verify_roundtrip(world, &st_fwd)?;
            drop(st_fwd);

            world.barrier();
            let mut win2 = alloc_counter::PeakWindow::start();
            let mut st_inv = build(true, Some(&mut win2))?;
            world.barrier();
            let pre_i1 = alloc_counter::snapshot();
            step_inv(&mut st_inv)?;
            let post_i1 = alloc_counter::snapshot();

            world.barrier();
            let pre_pif1 = alloc_counter::snapshot();
            step_fwd(&mut st_inv)?;
            let post_pif1 = alloc_counter::snapshot();

            world.barrier();
            let pre_i2 = alloc_counter::snapshot();
            step_inv(&mut st_inv)?;
            let post_i2 = alloc_counter::snapshot();

            world.barrier();
            let pre_pif2 = alloc_counter::snapshot();
            step_fwd(&mut st_inv)?;
            let post_pif2 = alloc_counter::snapshot();
            let peak_win2 = win2.finish(post_pif2);
            drop(st_inv);

            let f1 = post_f1.alloc_calls.saturating_sub(pre_f1.alloc_calls) as u64;
            let f2 = post_f2.alloc_calls.saturating_sub(pre_f2.alloc_calls) as u64;
            let pfi1 = post_pfi1.alloc_calls.saturating_sub(pre_pfi1.alloc_calls) as u64;
            let pfi2 = post_win1.alloc_calls.saturating_sub(pre_i2_w1.alloc_calls) as u64;
            let i1 = post_i1.alloc_calls.saturating_sub(pre_i1.alloc_calls) as u64;
            let pif1 = post_pif1.alloc_calls.saturating_sub(pre_pif1.alloc_calls) as u64;
            let i2 = post_i2.alloc_calls.saturating_sub(pre_i2.alloc_calls) as u64;
            let pif2 = post_pif2.alloc_calls.saturating_sub(pre_pif2.alloc_calls) as u64;
            let fb1 = post_f1.alloc_bytes.saturating_sub(pre_f1.alloc_bytes) as u64;
            let fb2 = post_f2.alloc_bytes.saturating_sub(pre_f2.alloc_bytes) as u64;
            let pfib1 = post_pfi1.alloc_bytes.saturating_sub(pre_pfi1.alloc_bytes) as u64;
            let pfib2 = post_win1.alloc_bytes.saturating_sub(pre_i2_w1.alloc_bytes) as u64;
            let ib1 = post_i1.alloc_bytes.saturating_sub(pre_i1.alloc_bytes) as u64;
            let pifb1 = post_pif1.alloc_bytes.saturating_sub(pre_pif1.alloc_bytes) as u64;
            let ib2 = post_i2.alloc_bytes.saturating_sub(pre_i2.alloc_bytes) as u64;
            let pifb2 = post_pif2.alloc_bytes.saturating_sub(pre_pif2.alloc_bytes) as u64;
            let local_peak = peak_win1.0.max(peak_win2.0) as u64;
            let cpu_engine_peak_windows = match (peak_win1.1, peak_win2.1) {
                (Some(a), Some(b)) => Some(CpuEnginePeakWindows {
                    forward_first: gather_engine_peaks(world, Some(a))?.unwrap_or_default(),
                    inverse_first: Some(gather_engine_peaks(world, Some(b))?.unwrap_or_default()),
                }),
                (None, None) => None,
                _ => {
                    return Err(
                        "one out-of-place gate window built a CpuEngine and the other did not"
                            .to_string(),
                    );
                }
            };

            Ok(CellOutcome::Gates(Box::new(GateMetrics {
                plan_ms,
                first_exec_ms,
                fwd_first_by_rank: gather_ranks_u64(world, f1),
                fwd_steady_by_rank: gather_ranks_u64(world, f2),
                post_fwd_inv_first_by_rank: gather_ranks_u64(world, pfi1),
                post_fwd_inv_steady_by_rank: gather_ranks_u64(world, pfi2),
                inv_first_independent: true,
                inv_first_by_rank: Some(gather_ranks_u64(world, i1)),
                post_inv_fwd_first_by_rank: Some(gather_ranks_u64(world, pif1)),
                inv_steady_by_rank: gather_ranks_u64(world, i2),
                post_inv_fwd_steady_by_rank: Some(gather_ranks_u64(world, pif2)),
                fwd_first_bytes_by_rank: gather_ranks_u64(world, fb1),
                fwd_steady_bytes_by_rank: gather_ranks_u64(world, fb2),
                post_fwd_inv_first_bytes_by_rank: gather_ranks_u64(world, pfib1),
                post_fwd_inv_steady_bytes_by_rank: gather_ranks_u64(world, pfib2),
                inv_first_bytes_by_rank: Some(gather_ranks_u64(world, ib1)),
                post_inv_fwd_first_bytes_by_rank: Some(gather_ranks_u64(world, pifb1)),
                inv_steady_bytes_by_rank: gather_ranks_u64(world, ib2),
                post_inv_fwd_steady_bytes_by_rank: Some(gather_ranks_u64(world, pifb2)),
                transport_fwd_by_rank: Vec::new(),
                transport_inv_by_rank: Vec::new(),
                max_rank_peak_live_bytes: allreduce_max_u64(world, local_peak) as usize,
                cpu_engine_peak_windows,
            })))
        }
        Mode::Verify => {
            let mut st = build(false, None)?;
            let vprep = prep_verify(world, &st)?;
            step_fwd(&mut st)?;
            verify_fwd(world, &st, vprep)?;
            step_inv(&mut st)?;
            step_fwd(&mut st)?;
            step_inv(&mut st)?;
            verify_roundtrip(world, &st)?;
            Ok(CellOutcome::Verified {
                steady_allocs: None,
                steady_alloc_bytes: None,
                inv_steady_allocs: None,
                inv_steady_alloc_bytes: None,
            })
        }
        Mode::Run { prime_ms, reps } => {
            let mut st = build(false, None)?;
            let samples = dist_timed_loop(world, prime_ms, reps, &mut st, step_fwd, step_inv)?;
            Ok(CellOutcome::Timed(samples))
        }
    }
}

fn dist_measure_inplace<P, V>(
    (world, mode): (&SimpleCommunicator, Mode),
    build: impl Fn(Option<&mut alloc_counter::PeakWindow>) -> Result<P, String>,
    prep_verify: impl FnOnce(&SimpleCommunicator, &P) -> Result<V, String>,
    mut step_fwd: impl FnMut(&mut P) -> Result<(), String>,
    verify_fwd: impl FnOnce(&SimpleCommunicator, &P, V) -> Result<(), String>,
    mut step_inv: impl FnMut(&mut P) -> Result<(), String>,
    verify_roundtrip: impl FnOnce(&SimpleCommunicator, &P) -> Result<(), String>,
) -> Result<CellOutcome, String> {
    match mode {
        Mode::Gates => {
            world.barrier();
            let mut window = alloc_counter::PeakWindow::start();
            let t_plan = Instant::now();
            let mut st = build(Some(&mut window))?;
            let plan_ms = allreduce_max_f64(world, t_plan.elapsed().as_secs_f64() * 1e3);

            world.barrier();
            let pre_f1 = alloc_counter::snapshot();
            let t_first = Instant::now();
            step_fwd(&mut st)?;
            let first_exec_ms = allreduce_max_f64(world, t_first.elapsed().as_secs_f64() * 1e3);
            let post_f1 = alloc_counter::snapshot();

            world.barrier();
            let pre_i1 = alloc_counter::snapshot();
            step_inv(&mut st)?;
            let post_i1 = alloc_counter::snapshot();

            world.barrier();
            let pre_f2 = alloc_counter::snapshot();
            step_fwd(&mut st)?;
            let post_f2 = alloc_counter::snapshot();

            world.barrier();
            let pre_i2 = alloc_counter::snapshot();
            step_inv(&mut st)?;
            let post_i2 = alloc_counter::snapshot();

            let local_peak_delta = window.finish(post_i2);
            verify_roundtrip(world, &st)?;

            let f1 = post_f1.alloc_calls.saturating_sub(pre_f1.alloc_calls) as u64;
            let f2 = post_f2.alloc_calls.saturating_sub(pre_f2.alloc_calls) as u64;
            let i1 = post_i1.alloc_calls.saturating_sub(pre_i1.alloc_calls) as u64;
            let i2 = post_i2.alloc_calls.saturating_sub(pre_i2.alloc_calls) as u64;
            let fb1 = post_f1.alloc_bytes.saturating_sub(pre_f1.alloc_bytes) as u64;
            let fb2 = post_f2.alloc_bytes.saturating_sub(pre_f2.alloc_bytes) as u64;
            let ib1 = post_i1.alloc_bytes.saturating_sub(pre_i1.alloc_bytes) as u64;
            let ib2 = post_i2.alloc_bytes.saturating_sub(pre_i2.alloc_bytes) as u64;

            Ok(CellOutcome::Gates(Box::new(GateMetrics {
                plan_ms,
                first_exec_ms,
                fwd_first_by_rank: gather_ranks_u64(world, f1),
                fwd_steady_by_rank: gather_ranks_u64(world, f2),
                post_fwd_inv_first_by_rank: gather_ranks_u64(world, i1),
                post_fwd_inv_steady_by_rank: gather_ranks_u64(world, i2),
                inv_first_independent: false,
                inv_first_by_rank: None,
                post_inv_fwd_first_by_rank: None,
                inv_steady_by_rank: gather_ranks_u64(world, i2),
                post_inv_fwd_steady_by_rank: None,
                fwd_first_bytes_by_rank: gather_ranks_u64(world, fb1),
                fwd_steady_bytes_by_rank: gather_ranks_u64(world, fb2),
                post_fwd_inv_first_bytes_by_rank: gather_ranks_u64(world, ib1),
                post_fwd_inv_steady_bytes_by_rank: gather_ranks_u64(world, ib2),
                inv_first_bytes_by_rank: None,
                post_inv_fwd_first_bytes_by_rank: None,
                inv_steady_bytes_by_rank: gather_ranks_u64(world, ib2),
                post_inv_fwd_steady_bytes_by_rank: None,
                transport_fwd_by_rank: Vec::new(),
                transport_inv_by_rank: Vec::new(),
                max_rank_peak_live_bytes: allreduce_max_u64(world, local_peak_delta.0 as u64)
                    as usize,
                cpu_engine_peak_windows: gather_engine_peaks(world, local_peak_delta.1)?.map(
                    |peaks| CpuEnginePeakWindows {
                        forward_first: peaks,
                        inverse_first: None,
                    },
                ),
            })))
        }
        Mode::Verify => {
            let mut st = build(None)?;
            let vprep = prep_verify(world, &st)?;
            step_fwd(&mut st)?;
            verify_fwd(world, &st, vprep)?;
            step_inv(&mut st)?;
            step_fwd(&mut st)?;
            step_inv(&mut st)?;
            verify_roundtrip(world, &st)?;
            Ok(CellOutcome::Verified {
                steady_allocs: None,
                steady_alloc_bytes: None,
                inv_steady_allocs: None,
                inv_steady_alloc_bytes: None,
            })
        }
        Mode::Run { prime_ms, reps } => {
            let mut st = build(None)?;
            let samples = dist_timed_loop(world, prime_ms, reps, &mut st, step_fwd, step_inv)?;
            Ok(CellOutcome::Timed(samples))
        }
    }
}

fn check_dist_complex_fn<R: BenchScalar>(
    world: &SimpleCommunicator,
    label: &str,
    actual: &[Complex<R>],
    expected_len: usize,
    expected_at: impl Fn(usize) -> Complex<R>,
    scale: usize,
) -> Result<(), String> {
    let mut local_max_err = 0.0_f64;
    let mut local_max_ref = 0.0_f64;
    if actual.len() != expected_len {
        local_max_err = f64::INFINITY;
    } else {
        for (idx, a) in actual.iter().enumerate() {
            let e = expected_at(idx);
            let (ar, ai) = (R::to_f64(a.re), R::to_f64(a.im));
            let (er, ei) = (R::to_f64(e.re), R::to_f64(e.im));
            if !ar.is_finite() || !ai.is_finite() || !er.is_finite() || !ei.is_finite() {
                local_max_err = f64::INFINITY;
                break;
            }
            let err = (ar - er).abs().max((ai - ei).abs());
            local_max_err = local_max_err.max(err);
            local_max_ref = local_max_ref.max(er.abs().max(ei.abs()));
        }
    }
    let global_err = allreduce_max_f64(world, local_max_err);
    let global_ref = allreduce_max_f64(world, local_max_ref);
    let limit = R::tol() * (1.0 + scale as f64).sqrt() * (1.0 + global_ref);
    if !global_err.is_finite() || global_err > limit {
        return Err(format!(
            "MISMATCH {label}: max_err={global_err:e} > limit={limit:e}"
        ));
    }
    Ok(())
}

fn check_dist_real_fn<R: BenchScalar>(
    world: &SimpleCommunicator,
    label: &str,
    actual: &[R],
    expected_len: usize,
    expected_at: impl Fn(usize) -> R,
    scale: usize,
) -> Result<(), String> {
    let mut local_max_err = 0.0_f64;
    let mut local_max_ref = 0.0_f64;
    if actual.len() != expected_len {
        local_max_err = f64::INFINITY;
    } else {
        for (idx, &a) in actual.iter().enumerate() {
            let av = R::to_f64(a);
            let ev = R::to_f64(expected_at(idx));
            if !av.is_finite() || !ev.is_finite() {
                local_max_err = f64::INFINITY;
                break;
            }
            local_max_err = local_max_err.max((av - ev).abs());
            local_max_ref = local_max_ref.max(ev.abs());
        }
    }
    let global_err = allreduce_max_f64(world, local_max_err);
    let global_ref = allreduce_max_f64(world, local_max_ref);
    let limit = R::tol() * (1.0 + scale as f64).sqrt() * (1.0 + global_ref);
    if !global_err.is_finite() || global_err > limit {
        return Err(format!(
            "MISMATCH {label}: max_err={global_err:e} > limit={limit:e}"
        ));
    }
    Ok(())
}

fn sample_rank_complex<R: BenchScalar>(rank: usize, idx: usize) -> Complex<R> {
    R::sample_complex(idx.wrapping_add(rank.wrapping_mul(131)))
}

fn sample_rank_real<R: BenchScalar>(rank: usize, idx: usize) -> R {
    R::sample_real(idx.wrapping_add(rank.wrapping_mul(131)))
}

fn seed_complex_slice<R: BenchScalar>(rank: usize, slice: &mut [Complex<R>]) {
    for (i, slot) in slice.iter_mut().enumerate() {
        *slot = sample_rank_complex(rank, i);
    }
}

fn seed_real_slice<R: BenchScalar>(rank: usize, slice: &mut [R]) {
    for (i, slot) in slice.iter_mut().enumerate() {
        *slot = sample_rank_real(rank, i);
    }
}

#[cfg(not(measured_e2))]
fn eval_dist_c2c_oop<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: ExtraShape,
    method: TransposeMethod,
    use_fftw: bool,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + Equivalence,
    Complex<R>: Equivalence,
{
    let rank = world.rank() as usize;
    let vol = dims[0] * dims[1] * dims[2];
    struct State<R: FftReal> {
        plan: C2cPlan<R, 3, 2>,
        src: PencilArray<Complex<R>, 3, 2>,
        mid: PencilArray<Complex<R>, 3, 2>,
        dst: PencilArray<Complex<R>, 3, 2>,
        ws: C2cOutOfPlaceWorkspace<R, 3, 2>,
    }
    let build = |seed_mid: bool,
                 _window: Option<&mut alloc_counter::PeakWindow>|
     -> Result<State<R>, String> {
        let base = C2cPlan::<R, 3, 2>::from_shape_with_method(
            Arc::clone(topology),
            dims,
            extra.clone(),
            method,
        )
        .map_err(|e| e.to_string())?;
        let plan = if use_fftw {
            base.with_fftw(PlanOptions::default())
                .map_err(|e| e.to_string())?
        } else {
            base
        };
        let mut src = plan.allocate_input().map_err(|e| e.to_string())?;
        let mut mid = plan.allocate_output().map_err(|e| e.to_string())?;
        if seed_mid {
            seed_complex_slice(rank, mid.as_mut_slice());
        } else {
            seed_complex_slice(rank, src.as_mut_slice());
        }
        let dst = plan.allocate_input().map_err(|e| e.to_string())?;
        let ws = plan
            .allocate_out_of_place_workspace()
            .map_err(|e| e.to_string())?;
        Ok(State {
            plan,
            src,
            mid,
            dst,
            ws,
        })
    };

    dist_measure_oop(
        (world, mode),
        build,
        |w, s| compute_expected_mode_001_complex(w, s.src.view(), dims, [AxisKernel::Fft; 3]),
        |s| {
            s.plan
                .forward(&s.src, &mut s.mid, &mut s.ws)
                .map_err(|e| e.to_string())
        },
        |w, s, want| assert_dist_mode_001_complex(w, "dist_c2c_oop", s.mid.view(), dims, want, vol),
        |s| {
            s.plan
                .inverse(&s.mid, &mut s.dst, &mut s.ws)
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

#[cfg(not(measured_e2))]
fn eval_dist_c2c_inplace<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: ExtraShape,
    method: TransposeMethod,
    use_fftw: bool,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + Equivalence,
    Complex<R>: Equivalence,
{
    let rank = world.rank() as usize;
    let vol = dims[0] * dims[1] * dims[2];
    struct State<R: FftReal> {
        plan: C2cPlan<R, 3, 2>,
        arr: C2cInPlaceArray<R, 3, 2>,
        ws: C2cInPlaceWorkspace<R, 3, 2>,
    }
    dist_measure_inplace(
        (world, mode),
        |_window: Option<&mut alloc_counter::PeakWindow>| {
            let base = C2cPlan::<R, 3, 2>::from_shape_with_method(
                Arc::clone(topology),
                dims,
                extra.clone(),
                method,
            )
            .map_err(|e| e.to_string())?;
            let plan = if use_fftw {
                base.with_fftw(PlanOptions::default())
                    .map_err(|e| e.to_string())?
            } else {
                base
            };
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
                .forward_in_place(&mut s.arr, &mut s.ws)
                .map_err(|e| e.to_string())
        },
        |w, s, want| {
            let view = s.arr.view().map_err(|e| e.to_string())?;
            assert_dist_mode_001_complex(w, "dist_c2c_inplace", view, dims, want, vol)
        },
        |s| {
            s.plan
                .inverse_in_place(&mut s.arr, &mut s.ws)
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

fn analytic_3d_hermitian_mode<R: BenchScalar>(
    real_dims: [usize; 3],
    batch_idx: usize,
    g: [usize; 3],
) -> Complex<R> {
    let sb = 1.0 + 0.125 * ((batch_idx % 8) as f64);
    let [k0, k1, k2] = crate::local::asymmetric_mode_3d(real_dims);
    if g == [0, 0, 0] {
        Complex::new(R::from_f64(1.25 * sb), R::zero_r())
    } else if g == [k0, k1, k2] {
        Complex::new(R::from_f64(0.375 * sb), R::from_f64(-0.625 * sb))
    } else if k0 == 0 && g == [0, real_dims[1] - k1, real_dims[2] - k2] {
        Complex::new(R::from_f64(0.375 * sb), R::from_f64(0.625 * sb))
    } else {
        R::zero_c()
    }
}

fn seed_analytic_3d_hermitian<R: BenchScalar>(
    arr: &mut PencilArray<Complex<R>, 3, 2>,
    real_dims: [usize; 3],
) {
    arr.as_mut_slice().fill(R::zero_c());
    let batch_len = arr.extra_shape().dimensions()[0];
    let [k0, k1, k2] = crate::local::asymmetric_mode_3d(real_dims);
    for b in 0..batch_len {
        let idx_b = [b];
        for pt in [
            [0, 0, 0],
            [k0, k1, k2],
            [0, real_dims[1] - k1, real_dims[2] - k2],
        ] {
            if let Some(slot) = arr.get_global_mut(&idx_b, pt) {
                *slot = analytic_3d_hermitian_mode(real_dims, b, pt);
            }
        }
    }
}

/// Expected real value of the C2R forward transform of the seeded Hermitian
/// spectrum at global point `g`.
///
/// When [`crate::local::asymmetric_mode_3d`] returns `[0, 0, 0]` the only
/// non-zero mode coincides with DC: `seed_analytic_3d_hermitian` stores it as
/// the single DC value `1.25`, so the conjugate-pair term must not be added a
/// second time.
fn analytic_3d_c2r_real_value(real_dims: [usize; 3], batch_idx: usize, g: [usize; 3]) -> f64 {
    let sb = 1.0 + 0.125 * ((batch_idx % 8) as f64);
    let [k0, k1, k2] = crate::local::asymmetric_mode_3d(real_dims);
    if [k0, k1, k2] == [0, 0, 0] {
        return 1.25 * sb;
    }
    let phi = TAU
        * ((k0 as f64) * (g[0] as f64) / (real_dims[0] as f64)
            + (k1 as f64) * (g[1] as f64) / (real_dims[1] as f64)
            + (k2 as f64) * (g[2] as f64) / (real_dims[2] as f64));
    sb * (1.25 + 2.0 * (0.375 * phi.cos() + 0.625 * phi.sin()))
}

fn check_analytic_3d_c2r_real<R: BenchScalar>(
    world: &SimpleCommunicator,
    label: &str,
    arr: &PencilArray<R, 3, 2>,
    real_dims: [usize; 3],
    scale: usize,
) -> Result<(), String> {
    let batch_len = arr.extra_shape().dimensions()[0];
    let ranges = arr.pencil().local_ranges();
    let mut local_max_err = 0.0_f64;
    let mut local_max_ref = 0.0_f64;
    for b in 0..batch_len {
        let idx_b = [b];
        for g0 in ranges[0].clone() {
            for g1 in ranges[1].clone() {
                for g2 in ranges[2].clone() {
                    let want = analytic_3d_c2r_real_value(real_dims, b, [g0, g1, g2]);
                    let got = arr
                        .get_global(&idx_b, [g0, g1, g2])
                        .ok_or("missing global point in check_analytic_3d_c2r_real")?;
                    let gv = R::to_f64(*got);
                    if !gv.is_finite() {
                        local_max_err = f64::INFINITY;
                        break;
                    }
                    local_max_err = local_max_err.max((gv - want).abs());
                    local_max_ref = local_max_ref.max(want.abs());
                }
            }
        }
    }
    let global_err = allreduce_max_f64(world, local_max_err);
    let global_ref = allreduce_max_f64(world, local_max_ref);
    let limit = R::tol() * (1.0 + scale as f64).sqrt() * (1.0 + global_ref);
    if !global_err.is_finite() || global_err > limit {
        return Err(format!(
            "MISMATCH {label}: max_err={global_err:e} > limit={limit:e}"
        ));
    }
    Ok(())
}

fn check_analytic_3d_hermitian_spec<R: BenchScalar>(
    world: &SimpleCommunicator,
    label: &str,
    arr: &PencilArray<Complex<R>, 3, 2>,
    real_dims: [usize; 3],
    scale: usize,
) -> Result<(), String> {
    let batch_len = arr.extra_shape().dimensions()[0];
    let ranges = arr.pencil().local_ranges();
    let mut local_max_err = 0.0_f64;
    let mut local_max_ref = 0.0_f64;
    for b in 0..batch_len {
        let idx_b = [b];
        for g0 in ranges[0].clone() {
            for g1 in ranges[1].clone() {
                for g2 in ranges[2].clone() {
                    let want = analytic_3d_hermitian_mode::<R>(real_dims, b, [g0, g1, g2]);
                    let got = arr
                        .get_global(&idx_b, [g0, g1, g2])
                        .ok_or("missing global point in check_analytic_3d_hermitian_spec")?;
                    let (gr, gi) = (R::to_f64(got.re), R::to_f64(got.im));
                    let (wr, wi) = (R::to_f64(want.re), R::to_f64(want.im));
                    if !gr.is_finite() || !gi.is_finite() {
                        local_max_err = f64::INFINITY;
                        break;
                    }
                    local_max_err = local_max_err.max((gr - wr).abs().max((gi - wi).abs()));
                    local_max_ref = local_max_ref.max(wr.abs().max(wi.abs()));
                }
            }
        }
    }
    let global_err = allreduce_max_f64(world, local_max_err);
    let global_ref = allreduce_max_f64(world, local_max_ref);
    let limit = R::tol() * (1.0 + scale as f64).sqrt() * (1.0 + global_ref);
    if !global_err.is_finite() || global_err > limit {
        return Err(format!(
            "MISMATCH {label}: max_err={global_err:e} > limit={limit:e}"
        ));
    }
    Ok(())
}

#[cfg(not(measured_e2))]
fn eval_dist_r2c_oop<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: ExtraShape,
    method: TransposeMethod,
    use_fftw: bool,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + Equivalence,
    Complex<R>: Equivalence,
{
    let rank = world.rank() as usize;
    let vol = dims[0] * dims[1] * dims[2];
    let make_plan = || -> Result<R2cPlan<R, 3, 2>, String> {
        let base = R2cPlan::<R, 3, 2>::from_shape_with_method(
            Arc::clone(topology),
            dims,
            extra.clone(),
            method,
        )
        .map_err(|e| e.to_string())?;
        if use_fftw {
            base.with_fftw(PlanOptions::default())
                .map_err(|e| e.to_string())
        } else {
            Ok(base)
        }
    };

    struct State<R: FftReal> {
        plan: R2cPlan<R, 3, 2>,
        src: PencilArray<R, 3, 2>,
        mid: PencilArray<Complex<R>, 3, 2>,
        dst: PencilArray<R, 3, 2>,
        ws: R2cWorkspace<R, 3, 2>,
    }
    let build = |seed_mid: bool,
                 _window: Option<&mut alloc_counter::PeakWindow>|
     -> Result<State<R>, String> {
        let plan = make_plan()?;
        let mut src = plan.allocate_input().map_err(|e| e.to_string())?;
        let mut mid = plan.allocate_output().map_err(|e| e.to_string())?;
        seed_real_slice(rank, src.as_mut_slice());
        if seed_mid {
            seed_analytic_3d_hermitian(&mut mid, dims);
        }
        let dst = plan.allocate_input().map_err(|e| e.to_string())?;
        let ws = plan.allocate_workspace().map_err(|e| e.to_string())?;
        Ok(State {
            plan,
            src,
            mid,
            dst,
            ws,
        })
    };

    dist_measure_oop(
        (world, mode),
        build,
        |w, s| compute_expected_mode_001_real(w, s.src.view(), dims, [AxisKernel::Fft; 3]),
        |s| {
            s.plan
                .forward(&s.src, &mut s.mid, &mut s.ws)
                .map_err(|e| e.to_string())
        },
        |w, s, want| assert_dist_mode_001_complex(w, "dist_r2c_oop", s.mid.view(), dims, want, vol),
        |s| {
            s.plan
                .inverse(&s.mid, &mut s.dst, &mut s.ws)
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

#[cfg(not(measured_e2))]
fn eval_dist_c2r_oop<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: ExtraShape,
    method: TransposeMethod,
    use_fftw: bool,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + Equivalence,
    Complex<R>: Equivalence,
{
    let rank = world.rank() as usize;
    let real_len = dims[0];
    let complex_shape = [dims[0] / 2 + 1, dims[1], dims[2]];
    let vol = dims[0] * dims[1] * dims[2];
    let make_plan = || -> Result<C2rPlan<R, 3, 2>, String> {
        let base = C2rPlan::<R, 3, 2>::from_shape_with_selection_and_layout(
            Arc::clone(topology),
            complex_shape,
            real_len,
            extra.clone(),
            AxisSelection::all(),
            DistributedLayout {
                transpose_method: method,
                ..DistributedLayout::default()
            },
        )
        .map_err(|e| e.to_string())?;
        if use_fftw {
            base.with_fftw(PlanOptions::default())
                .map_err(|e| e.to_string())
        } else {
            Ok(base)
        }
    };

    struct State<R: FftReal> {
        plan: C2rPlan<R, 3, 2>,
        spec_src: PencilArray<Complex<R>, 3, 2>,
        real_mid: PencilArray<R, 3, 2>,
        spec_dst: PencilArray<Complex<R>, 3, 2>,
        ws: C2rWorkspace<R, 3, 2>,
    }
    let build = |seed_real_for_inv: bool,
                 _window: Option<&mut alloc_counter::PeakWindow>|
     -> Result<State<R>, String> {
        let plan = make_plan()?;
        let mut spec_src = plan.allocate_input().map_err(|e| e.to_string())?;
        let mut real_mid = plan.allocate_output().map_err(|e| e.to_string())?;
        seed_analytic_3d_hermitian(&mut spec_src, dims);
        if seed_real_for_inv {
            seed_real_slice(rank, real_mid.as_mut_slice());
        }
        let spec_dst = plan.allocate_input().map_err(|e| e.to_string())?;
        let ws = plan.allocate_workspace().map_err(|e| e.to_string())?;
        Ok(State {
            plan,
            spec_src,
            real_mid,
            spec_dst,
            ws,
        })
    };

    dist_measure_oop(
        (world, mode),
        build,
        |_w, _s| Ok(()),
        |s| {
            // `C2rPlan::forward` computes unnormalized positive-sign C2R (`complex -> real`),
            // and `C2rPlan::inverse` computes normalized negative-sign R2C (`real -> complex`).
            s.plan
                .forward(&s.spec_src, &mut s.real_mid, &mut s.ws)
                .map_err(|e| e.to_string())
        },
        |w, s, ()| check_analytic_3d_c2r_real(w, "dist_c2r_fwd_oracle", &s.real_mid, dims, vol),
        |s| {
            s.plan
                .inverse(&s.real_mid, &mut s.spec_dst, &mut s.ws)
                .map_err(|e| e.to_string())
        },
        |w, s| check_analytic_3d_hermitian_spec(w, "dist_c2r_roundtrip", &s.spec_dst, dims, vol),
    )
}

#[cfg(not(measured_e2))]
fn eval_dist_r2r_oop<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: ExtraShape,
    method: TransposeMethod,
    use_fftw: bool,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + R2rScalar<Real = R> + Equivalence,
{
    let rank = world.rank() as usize;
    let vol = dims[0] * dims[1] * dims[2] * 8;
    let kinds = [Some(R2rKind::DctII); 3];
    struct State<R: R2rScalar> {
        plan: R2rPlan<R, 3, 2>,
        src: PencilArray<R, 3, 2>,
        mid: PencilArray<R, 3, 2>,
        dst: PencilArray<R, 3, 2>,
        ws: R2rWorkspace<R, 3, 2>,
    }
    let build = |seed_mid: bool,
                 _window: Option<&mut alloc_counter::PeakWindow>|
     -> Result<State<R>, String> {
        let base = R2rPlan::<R, 3, 2>::from_shape_with_method(
            Arc::clone(topology),
            dims,
            extra.clone(),
            kinds,
            method,
        )
        .map_err(|e| e.to_string())?;
        let plan = if use_fftw {
            base.with_fftw(PlanOptions::default())
                .map_err(|e| e.to_string())?
        } else {
            base
        };
        let mut src = plan.allocate_input().map_err(|e| e.to_string())?;
        let mut mid = plan.allocate_output().map_err(|e| e.to_string())?;
        if seed_mid {
            seed_real_slice(rank, mid.as_mut_slice());
        } else {
            seed_real_slice(rank, src.as_mut_slice());
        }
        let dst = plan.allocate_input().map_err(|e| e.to_string())?;
        let ws = plan.allocate_workspace().map_err(|e| e.to_string())?;
        Ok(State {
            plan,
            src,
            mid,
            dst,
            ws,
        })
    };

    dist_measure_oop(
        (world, mode),
        build,
        |w, s| {
            let (re, _) =
                compute_expected_mode_001_real(w, s.src.view(), dims, [AxisKernel::DctII; 3])?;
            Ok(re)
        },
        |s| {
            s.plan
                .forward(&s.src, &mut s.mid, &mut s.ws)
                .map_err(|e| e.to_string())
        },
        |w, s, want| assert_dist_mode_001_real(w, "dist_r2r_oop", s.mid.view(), dims, want, vol),
        |s| {
            s.plan
                .inverse(&s.mid, &mut s.dst, &mut s.ws)
                .map_err(|e| e.to_string())
        },
        |w, s| {
            let n = s.dst.len();
            check_dist_real_fn(
                w,
                "dist_r2r_oop",
                s.dst.as_slice(),
                n,
                |i| sample_rank_real(rank, i),
                vol,
            )
        },
    )
}

#[cfg(not(measured_e2))]
fn eval_dist_r2r_inplace<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: ExtraShape,
    method: TransposeMethod,
    use_fftw: bool,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + R2rScalar<Real = R> + Equivalence,
{
    let rank = world.rank() as usize;
    let vol = dims[0] * dims[1] * dims[2] * 8;
    let kinds = [Some(R2rKind::DctII); 3];
    struct State<R: R2rScalar> {
        plan: R2rPlan<R, 3, 2>,
        arr: R2rInPlaceArray<R, 3, 2>,
        ws: R2rInPlaceWorkspace<R, 3, 2>,
    }
    dist_measure_inplace(
        (world, mode),
        |_window: Option<&mut alloc_counter::PeakWindow>| {
            let base = R2rPlan::<R, 3, 2>::from_shape_with_method(
                Arc::clone(topology),
                dims,
                extra.clone(),
                kinds,
                method,
            )
            .map_err(|e| e.to_string())?;
            let plan = if use_fftw {
                base.with_fftw(PlanOptions::default())
                    .map_err(|e| e.to_string())?
            } else {
                base
            };
            let mut arr = plan.allocate_in_place().map_err(|e| e.to_string())?;
            {
                let mut v = arr.view_mut().map_err(|e| e.to_string())?;
                seed_real_slice(rank, v.as_mut_slice());
            }
            let ws = plan
                .allocate_in_place_workspace()
                .map_err(|e| e.to_string())?;
            Ok(State { plan, arr, ws })
        },
        |w, s| {
            let view = s.arr.view().map_err(|e| e.to_string())?;
            let (re, _) = compute_expected_mode_001_real(w, view, dims, [AxisKernel::DctII; 3])?;
            Ok(re)
        },
        |s| {
            s.plan
                .forward_in_place(&mut s.arr, &mut s.ws)
                .map_err(|e| e.to_string())
        },
        |w, s, want| {
            let view = s.arr.view().map_err(|e| e.to_string())?;
            assert_dist_mode_001_real(w, "dist_r2r_inplace", view, dims, want, vol)
        },
        |s| {
            s.plan
                .inverse_in_place(&mut s.arr, &mut s.ws)
                .map_err(|e| e.to_string())
        },
        |w, s| {
            let view = s.arr.view().map_err(|e| e.to_string())?;
            let n = view.as_slice().len();
            check_dist_real_fn(
                w,
                "dist_r2r_inplace",
                view.as_slice(),
                n,
                |i| sample_rank_real(rank, i),
                vol,
            )
        },
    )
}

#[cfg(not(measured_e2))]
fn eval_dist_dht_oop<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: ExtraShape,
    method: TransposeMethod,
    use_fftw: bool,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + R2rScalar<Real = R> + Equivalence,
{
    let rank = world.rank() as usize;
    let vol = dims[0] * dims[1] * dims[2];
    struct State<R: R2rScalar> {
        plan: DhtPlan<R, 3, 2>,
        src: PencilArray<R, 3, 2>,
        mid: PencilArray<R, 3, 2>,
        dst: PencilArray<R, 3, 2>,
        ws: R2rWorkspace<R, 3, 2>,
    }
    let build = |seed_mid: bool,
                 _window: Option<&mut alloc_counter::PeakWindow>|
     -> Result<State<R>, String> {
        let base = DhtPlan::<R, 3, 2>::from_shape_with_method(
            Arc::clone(topology),
            dims,
            extra.clone(),
            method,
        )
        .map_err(|e| e.to_string())?;
        let plan = if use_fftw {
            base.with_fftw(PlanOptions::default())
                .map_err(|e| e.to_string())?
        } else {
            base
        };
        let mut src = plan.allocate_input().map_err(|e| e.to_string())?;
        let mut mid = plan.allocate_output().map_err(|e| e.to_string())?;
        if seed_mid {
            seed_real_slice(rank, mid.as_mut_slice());
        } else {
            seed_real_slice(rank, src.as_mut_slice());
        }
        let dst = plan.allocate_input().map_err(|e| e.to_string())?;
        let ws = plan.allocate_workspace().map_err(|e| e.to_string())?;
        Ok(State {
            plan,
            src,
            mid,
            dst,
            ws,
        })
    };

    dist_measure_oop(
        (world, mode),
        build,
        |w, s| {
            let (re, _) =
                compute_expected_mode_001_real(w, s.src.view(), dims, [AxisKernel::Dht; 3])?;
            Ok(re)
        },
        |s| {
            s.plan
                .forward(&s.src, &mut s.mid, &mut s.ws)
                .map_err(|e| e.to_string())
        },
        |w, s, want| assert_dist_mode_001_real(w, "dist_dht_oop", s.mid.view(), dims, want, vol),
        |s| {
            s.plan
                .inverse(&s.mid, &mut s.dst, &mut s.ws)
                .map_err(|e| e.to_string())
        },
        |w, s| {
            let n = s.dst.len();
            check_dist_real_fn(
                w,
                "dist_dht_oop",
                s.dst.as_slice(),
                n,
                |i| sample_rank_real(rank, i),
                vol,
            )
        },
    )
}

#[cfg(not(measured_e2))]
fn eval_dist_dht_inplace<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: ExtraShape,
    method: TransposeMethod,
    use_fftw: bool,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + R2rScalar<Real = R> + Equivalence,
{
    let rank = world.rank() as usize;
    let vol = dims[0] * dims[1] * dims[2];
    struct State<R: R2rScalar> {
        plan: DhtPlan<R, 3, 2>,
        arr: R2rInPlaceArray<R, 3, 2>,
        ws: R2rInPlaceWorkspace<R, 3, 2>,
    }
    dist_measure_inplace(
        (world, mode),
        |_window: Option<&mut alloc_counter::PeakWindow>| {
            let base = DhtPlan::<R, 3, 2>::from_shape_with_method(
                Arc::clone(topology),
                dims,
                extra.clone(),
                method,
            )
            .map_err(|e| e.to_string())?;
            let plan = if use_fftw {
                base.with_fftw(PlanOptions::default())
                    .map_err(|e| e.to_string())?
            } else {
                base
            };
            let mut arr = plan.allocate_in_place().map_err(|e| e.to_string())?;
            {
                let mut v = arr.view_mut().map_err(|e| e.to_string())?;
                seed_real_slice(rank, v.as_mut_slice());
            }
            let ws = plan
                .allocate_in_place_workspace()
                .map_err(|e| e.to_string())?;
            Ok(State { plan, arr, ws })
        },
        |w, s| {
            let view = s.arr.view().map_err(|e| e.to_string())?;
            let (re, _) = compute_expected_mode_001_real(w, view, dims, [AxisKernel::Dht; 3])?;
            Ok(re)
        },
        |s| {
            s.plan
                .forward_in_place(&mut s.arr, &mut s.ws)
                .map_err(|e| e.to_string())
        },
        |w, s, want| {
            let view = s.arr.view().map_err(|e| e.to_string())?;
            assert_dist_mode_001_real(w, "dist_dht_inplace", view, dims, want, vol)
        },
        |s| {
            s.plan
                .inverse_in_place(&mut s.arr, &mut s.ws)
                .map_err(|e| e.to_string())
        },
        |w, s| {
            let view = s.arr.view().map_err(|e| e.to_string())?;
            let n = view.as_slice().len();
            check_dist_real_fn(
                w,
                "dist_dht_inplace",
                view.as_slice(),
                n,
                |i| sample_rank_real(rank, i),
                vol,
            )
        },
    )
}

#[cfg(not(measured_e2))]
fn eval_dist_mixed_c2c_oop<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: ExtraShape,
    method: TransposeMethod,
    use_fftw: bool,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + Equivalence,
    Complex<R>: Equivalence,
{
    let rank = world.rank() as usize;
    let vol = dims[0] * dims[1] * dims[2] * 4;
    let transforms = [
        AxisTransform::Fft,
        AxisTransform::R2r(AxisR2rKind::Fftw(R2rKind::DctII)),
        AxisTransform::R2r(AxisR2rKind::Dht),
    ];
    let kernels = [AxisKernel::Fft, AxisKernel::DctII, AxisKernel::Dht];
    struct State<R: FftReal> {
        plan: MixedC2cPlan<R, 3, 2>,
        src: PencilArray<Complex<R>, 3, 2>,
        mid: PencilArray<Complex<R>, 3, 2>,
        dst: PencilArray<Complex<R>, 3, 2>,
        ws: MixedC2cWorkspace<R, 3, 2>,
    }
    let build = |seed_mid: bool,
                 _window: Option<&mut alloc_counter::PeakWindow>|
     -> Result<State<R>, String> {
        let base = MixedC2cPlan::<R, 3, 2>::from_shape_with_method(
            Arc::clone(topology),
            dims,
            extra.clone(),
            transforms,
            method,
        )
        .map_err(|e| e.to_string())?;
        let plan = if use_fftw {
            base.with_fftw(PlanOptions::default())
                .map_err(|e| e.to_string())?
        } else {
            base
        };
        let mut src = plan.allocate_input().map_err(|e| e.to_string())?;
        let mut mid = plan.allocate_output().map_err(|e| e.to_string())?;
        if seed_mid {
            seed_complex_slice(rank, mid.as_mut_slice());
        } else {
            seed_complex_slice(rank, src.as_mut_slice());
        }
        let dst = plan.allocate_input().map_err(|e| e.to_string())?;
        let ws = plan.allocate_workspace().map_err(|e| e.to_string())?;
        Ok(State {
            plan,
            src,
            mid,
            dst,
            ws,
        })
    };

    dist_measure_oop(
        (world, mode),
        build,
        |w, s| compute_expected_mode_001_complex(w, s.src.view(), dims, kernels),
        |s| {
            s.plan
                .forward(&s.src, &mut s.mid, &mut s.ws)
                .map_err(|e| e.to_string())
        },
        |w, s, want| {
            assert_dist_mode_001_complex(w, "dist_mixed_c2c_oop", s.mid.view(), dims, want, vol)
        },
        |s| {
            s.plan
                .inverse(&s.mid, &mut s.dst, &mut s.ws)
                .map_err(|e| e.to_string())
        },
        |w, s| {
            let n = s.dst.len();
            check_dist_complex_fn(
                w,
                "dist_mixed_c2c_oop",
                s.dst.as_slice(),
                n,
                |i| sample_rank_complex(rank, i),
                vol,
            )
        },
    )
}

#[cfg(not(measured_e2))]
fn eval_dist_mixed_c2c_inplace<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: ExtraShape,
    method: TransposeMethod,
    use_fftw: bool,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + Equivalence,
    Complex<R>: Equivalence,
{
    let rank = world.rank() as usize;
    let vol = dims[0] * dims[1] * dims[2] * 4;
    let transforms = [
        AxisTransform::Fft,
        AxisTransform::R2r(AxisR2rKind::Fftw(R2rKind::DctII)),
        AxisTransform::R2r(AxisR2rKind::Dht),
    ];
    let kernels = [AxisKernel::Fft, AxisKernel::DctII, AxisKernel::Dht];
    struct State<R: FftReal> {
        plan: MixedC2cPlan<R, 3, 2>,
        arr: MixedC2cInPlaceArray<R, 3, 2>,
        ws: MixedC2cInPlaceWorkspace<R, 3, 2>,
    }
    dist_measure_inplace(
        (world, mode),
        |_window: Option<&mut alloc_counter::PeakWindow>| {
            let base = MixedC2cPlan::<R, 3, 2>::from_shape_with_method(
                Arc::clone(topology),
                dims,
                extra.clone(),
                transforms,
                method,
            )
            .map_err(|e| e.to_string())?;
            let plan = if use_fftw {
                base.with_fftw(PlanOptions::default())
                    .map_err(|e| e.to_string())?
            } else {
                base
            };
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
            compute_expected_mode_001_complex(w, view, dims, kernels)
        },
        |s| {
            s.plan
                .forward_in_place(&mut s.arr, &mut s.ws)
                .map_err(|e| e.to_string())
        },
        |w, s, want| {
            let view = s.arr.view().map_err(|e| e.to_string())?;
            assert_dist_mode_001_complex(w, "dist_mixed_c2c_inplace", view, dims, want, vol)
        },
        |s| {
            s.plan
                .inverse_in_place(&mut s.arr, &mut s.ws)
                .map_err(|e| e.to_string())
        },
        |w, s| {
            let view = s.arr.view().map_err(|e| e.to_string())?;
            let n = view.as_slice().len();
            check_dist_complex_fn(
                w,
                "dist_mixed_c2c_inplace",
                view.as_slice(),
                n,
                |i| sample_rank_complex(rank, i),
                vol,
            )
        },
    )
}

#[cfg(not(measured_e2))]
fn seed_analytic_mixed_r2c_hermitian<R: BenchScalar>(
    arr: &mut PencilArray<Complex<R>, 3, 2>,
    real_dims: [usize; 3],
) {
    arr.as_mut_slice().fill(R::zero_c());
    let batch_len = arr.extra_shape().dimensions()[0];
    let [k0, k1, k2] = crate::local::asymmetric_mode_3d(real_dims);
    for b in 0..batch_len {
        let sb = 1.0 + 0.125 * ((b % 8) as f64);
        let idx_b = [b];
        if let Some(slot) = arr.get_global_mut(&idx_b, [0, 0, 0]) {
            *slot = Complex::new(R::from_f64(1.25 * sb), R::zero_r());
        }
        if k0 > 0 {
            if let Some(slot) = arr.get_global_mut(&idx_b, [k0, k1, k2]) {
                *slot = Complex::new(R::from_f64(0.375 * sb), R::from_f64(-0.625 * sb));
            }
        } else {
            if let Some(slot) = arr.get_global_mut(&idx_b, [0, k1, k2]) {
                *slot = Complex::new(R::from_f64(0.375 * sb), R::from_f64(-0.625 * sb));
            }
            if let Some(slot) = arr.get_global_mut(&idx_b, [0, k1, real_dims[2] - k2]) {
                *slot = Complex::new(R::from_f64(0.375 * sb), R::from_f64(0.625 * sb));
            }
        }
    }
}

#[cfg(not(measured_e2))]
fn eval_dist_mixed_r2c_oop<R>(
    world: &SimpleCommunicator,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
    extra: ExtraShape,
    method: TransposeMethod,
    use_fftw: bool,
    mode: Mode,
) -> Result<CellOutcome, String>
where
    R: BenchScalar + FftReal + Equivalence,
    Complex<R>: Equivalence,
{
    let rank = world.rank() as usize;
    let vol = dims[0] * dims[1] * dims[2] * 4;
    let transforms = [
        AxisTransform::Rfft,
        AxisTransform::R2r(AxisR2rKind::Fftw(R2rKind::DctII)),
        AxisTransform::Fft,
    ];
    let kernels = [AxisKernel::Fft, AxisKernel::DctII, AxisKernel::Fft];
    let make_plan = || -> Result<MixedR2cPlan<R, 3, 2>, String> {
        let base = MixedR2cPlan::<R, 3, 2>::from_shape_with_method(
            Arc::clone(topology),
            dims,
            extra.clone(),
            transforms,
            method,
        )
        .map_err(|e| e.to_string())?;
        if use_fftw {
            base.with_fftw(PlanOptions::default())
                .map_err(|e| e.to_string())
        } else {
            Ok(base)
        }
    };

    struct State<R: FftReal> {
        plan: MixedR2cPlan<R, 3, 2>,
        src: PencilArray<R, 3, 2>,
        mid: PencilArray<Complex<R>, 3, 2>,
        dst: PencilArray<R, 3, 2>,
        ws: MixedR2cWorkspace<R, 3, 2>,
    }
    let build = |seed_mid: bool,
                 _window: Option<&mut alloc_counter::PeakWindow>|
     -> Result<State<R>, String> {
        let plan = make_plan()?;
        let mut src = plan.allocate_input().map_err(|e| e.to_string())?;
        let mut mid = plan.allocate_output().map_err(|e| e.to_string())?;
        seed_real_slice(rank, src.as_mut_slice());
        if seed_mid {
            seed_analytic_mixed_r2c_hermitian(&mut mid, dims);
        }
        let dst = plan.allocate_input().map_err(|e| e.to_string())?;
        let ws = plan.allocate_workspace().map_err(|e| e.to_string())?;
        Ok(State {
            plan,
            src,
            mid,
            dst,
            ws,
        })
    };

    dist_measure_oop(
        (world, mode),
        build,
        |w, s| compute_expected_mode_001_real(w, s.src.view(), dims, kernels),
        |s| {
            s.plan
                .forward(&s.src, &mut s.mid, &mut s.ws)
                .map_err(|e| e.to_string())
        },
        |w, s, want| {
            assert_dist_mode_001_complex(w, "dist_mixed_r2c_oop", s.mid.view(), dims, want, vol)
        },
        |s| {
            s.plan
                .inverse(&s.mid, &mut s.dst, &mut s.ws)
                .map_err(|e| e.to_string())
        },
        |w, s| {
            let n = s.dst.len();
            check_dist_real_fn(
                w,
                "dist_mixed_r2c_oop",
                s.dst.as_slice(),
                n,
                |i| sample_rank_real(rank, i),
                vol,
            )
        },
    )
}

#[cfg(test)]
mod c2r_oracle_tests {
    use super::analytic_3d_c2r_real_value;

    #[test]
    fn dc_only_shape_counts_the_mode_once() {
        // 1x1x1 selects k=(0,0,0), which is the DC bin itself.
        assert_eq!(analytic_3d_c2r_real_value([1, 1, 1], 0, [0, 0, 0]), 1.25);
        assert_eq!(
            analytic_3d_c2r_real_value([2, 1, 1], 1, [0, 0, 0]),
            1.25 * 1.125
        );
    }

    #[test]
    fn declared_dist_len1_shape_keeps_the_pair_term() {
        // 1x24x24 selects k=(0,2,3); at the origin phi=0, so the pair adds 2*0.375.
        let want = analytic_3d_c2r_real_value([1, 24, 24], 0, [0, 0, 0]);
        assert!((want - 2.0).abs() < 1e-12, "want={want}");
    }
}
