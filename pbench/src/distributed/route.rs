//! E2 has no legacy stage geometry. Derive the route independently, following
//! the default pencil rules checked by pencil-rs `tests/unified_layout`.

use std::sync::Arc;

use pencil_array::{AxisPermutation, MpiTopology, Pencil};

use super::unified::Claim;
use super::{EdgeScalar, TypedEdge, push_non_identity_edge};

pub(super) struct Route {
    pub input: Arc<Pencil<3, 2>>,
    pub output: Arc<Pencil<3, 2>>,
    pub edges: Vec<TypedEdge>,
}

pub(super) fn derive(
    claim: Claim,
    topology: &Arc<MpiTopology<2>>,
    dims: [usize; 3],
) -> Result<Route, String> {
    let half = [dims[0] / 2 + 1, dims[1], dims[2]];
    // Axis zero is local on input. R2C reduces it before any transpose;
    // C2R expands it after the last one. Only half-spectra cross those edges.
    let (shape, order, scalar) = match claim {
        Claim::C2cOop | Claim::C2cInplace => (dims, [0, 1, 2], EdgeScalar::Complex),
        Claim::RealSame(..) => (dims, [0, 1, 2], EdgeScalar::Real),
        Claim::R2cOop => (half, [0, 1, 2], EdgeScalar::Complex),
        Claim::C2rOop => (half, [2, 1, 0], EdgeScalar::Complex),
    };
    let canonical =
        |shape| Pencil::new_default(Arc::clone(topology), shape).map_err(|e| e.to_string());
    let pencil = |shape, decomposition, permutation| {
        Pencil::new_permuted(
            Arc::clone(topology),
            shape,
            decomposition,
            AxisPermutation::new(permutation).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())
    };
    let input = canonical(if matches!(claim, Claim::C2rOop) {
        half
    } else {
        dims
    })?;
    let mut current = if matches!(claim, Claim::R2cOop) {
        canonical(half)?
    } else {
        Arc::clone(&input)
    };
    let mut edges = Vec::new();
    let mut decomposition = [1, 2];
    let mut permutation = [0, 1, 2];
    let mut local = 0;
    for axis in order {
        if let Some(slot) = decomposition.iter_mut().find(|slot| **slot == axis) {
            *slot = local;
        }
        local = axis;
        let position = permutation
            .iter()
            .position(|&a| a == axis)
            .expect("axis in permutation");
        permutation[..=position].rotate_right(1);
        let next = pencil(shape, decomposition, permutation)?;
        push_non_identity_edge(&mut edges, &current, &next, scalar);
        current = next;
    }
    let output = if matches!(claim, Claim::C2rOop) {
        pencil(dims, decomposition, permutation)?
    } else {
        current
    };
    Ok(Route {
        input,
        output,
        edges,
    })
}
