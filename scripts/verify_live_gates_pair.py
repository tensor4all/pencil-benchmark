#!/usr/bin/env python3
"""Verify live `pbench-launch gates` JSON outputs in CI and contract tests (stdlib-only).

Supports:
1. `--t0-local-gates <gates.json>`: verifies `T0` local suite gates JSON (`library_commit == T0`,
   `library_dirty == false`, positive `max_rank_peak_live_bytes`, `inv_first_independent == true`,
   and strictly zero first-call and steady-state allocations and requested bytes across all 8
   windows on all 176 active local cells, including `c2c_nd_inplace`).
2. `--t0-dist-gates <t0.json> --cand-dist-gates <cand.json>`: verifies raw `pbench-launch gates`
   distributed MPI JSON payloads for explicit `T0` and a distinct stateful non-`T0` revision,
   checking raw `library_commit` / `library_dirty`, per-rank vector lengths, call/byte consistency,
   transport splits, `true` + vectors on out-of-place vs `false` + `null` on stateful `*_inplace_*`,
   zero all-window warmup, zero shape-scaling across `32x32x32` and `64x64x64`, and zero
   steady-state or non-transport increase over `T0`.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys

T0_DEFAULT_SHA = "26c11b0275b19c76314bd4e845537907de28d997"


def _require_nonneg_int_vec(label: str, field: str, raw: object, ranks: int) -> list[int]:
    if (
        not isinstance(raw, list)
        or len(raw) != ranks
        or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in raw)
    ):
        raise ValueError(
            f"{label}: {field}={raw!r} must be a non-negative int list of length {ranks}"
        )
    return [int(x) for x in raw]


def _declared_local_cell_keys_from_suite(suite_yaml: pathlib.Path) -> set[str]:
    import itertools
    import yaml

    suite = yaml.safe_load(suite_yaml.read_text(encoding="utf-8"))
    groups = suite.get("family_groups") or {}
    active_keys: set[str] = set()
    for run_block in suite.get("runs") or []:
        dtypes = [str(x) for x in run_block["dtypes"]]
        engines = [str(x) for x in run_block["engines"]]
        orders = [str(x) for x in run_block.get("order", [""])]
        threads_list = [str(x) for x in run_block["threads"]]
        for pop in run_block["populations"]:
            fams: list[str] = []
            for g in pop["groups"]:
                for fam in groups.get(g, []):
                    if fam not in fams:
                        fams.append(fam)
            for fam, dt, order, shape, batch, eng, thr in itertools.product(
                fams, dtypes, orders, pop["n"], pop["batch"], engines, threads_list
            ):
                if eng == "fftw" and fam in ("c2c_nd_inplace", "local_transpose"):
                    continue
                dims = str(shape).split("x")
                if len(dims) == 1:
                    m = n = dims[0]
                    k = m if fam == "gemm" else ""
                elif len(dims) == 2:
                    m, n, k = dims[0], dims[1], ""
                else:
                    m, k, n = dims[0], dims[1], dims[2]
                active_keys.add(
                    "/".join((str(pop["regime"]), fam, dt, order, m, n, k, str(batch), eng, thr))
                )
    return active_keys


def verify_t0_local_zero_alloc_gates(
    local_gates_path: pathlib.Path,
    *,
    expected_t0_commit: str = T0_DEFAULT_SHA,
    expected_cells: int | None = 176,
    expected_cell_keys: set[str] | None = None,
) -> set[str]:
    return verify_local_policy_gates(
        local_gates_path,
        expected_commit=expected_t0_commit,
        nd_candidate_families=set(),
        expected_cells=expected_cells,
        expected_cell_keys=expected_cell_keys,
    )


def verify_local_policy_gates(
    local_gates_path: pathlib.Path,
    *,
    expected_commit: str,
    nd_candidate_families: set[str] | None = None,
    expected_cells: int | None = 176,
    expected_cell_keys: set[str] | None = None,
) -> set[str]:
    if not re.fullmatch(r"[0-9a-f]{40}", expected_commit):
        raise ValueError(f"{local_gates_path}: expected_commit={expected_commit!r} must be 40-hex")
    payload = json.loads(local_gates_path.read_text(encoding="utf-8"))
    if payload.get("library_commit") != expected_commit:
        raise ValueError(
            f"{local_gates_path}: library_commit={payload.get('library_commit')!r} != expected {expected_commit!r}"
        )
    if payload.get("library_dirty") is not False:
        raise ValueError(f"{local_gates_path}: library_dirty must be false")
    cells = payload.get("cells")
    if not isinstance(cells, dict) or not cells:
        raise ValueError(f"{local_gates_path}: missing non-empty local gate cells")
    if expected_cells is not None and len(cells) != expected_cells:
        raise ValueError(
            f"{local_gates_path}: expected {expected_cells} local gate cells, got {len(cells)}"
        )
    if expected_cell_keys is not None and set(cells) != expected_cell_keys:
        missing = sorted(expected_cell_keys - set(cells))[:5]
        unexpected = sorted(set(cells) - expected_cell_keys)[:5]
        raise ValueError(
            f"{local_gates_path}: cell key set mismatch against suite declaration "
            f"(missing={missing}, unexpected={unexpected})"
        )
    nd_fams = set(nd_candidate_families or set())
    window_call_byte_pairs = (
        ("fwd_first_by_rank", "fwd_first_bytes_by_rank"),
        ("fwd_steady_by_rank", "fwd_steady_bytes_by_rank"),
        ("post_fwd_inv_first_by_rank", "post_fwd_inv_first_bytes_by_rank"),
        ("post_fwd_inv_steady_by_rank", "post_fwd_inv_steady_bytes_by_rank"),
        ("inv_first_by_rank", "inv_first_bytes_by_rank"),
        ("inv_steady_by_rank", "inv_steady_bytes_by_rank"),
        ("post_inv_fwd_first_by_rank", "post_inv_fwd_first_bytes_by_rank"),
        ("post_inv_fwd_steady_by_rank", "post_inv_fwd_steady_bytes_by_rank"),
    )
    nd_groups: dict[tuple[str, ...], list[tuple[str, dict[str, int]]]] = {}
    for cell_key, metrics in sorted(cells.items()):
        if not isinstance(metrics, dict):
            raise ValueError(f"{local_gates_path} {cell_key}: expected JSON object")
        parts = cell_key.split("/")
        if len(parts) != 10 or not parts[0].startswith("local-") or int(parts[9]) != 1:
            raise ValueError(f"{local_gates_path} {cell_key}: unexpected local cell key")
        fam = parts[1]
        if metrics.get("inv_first_independent") is not True:
            raise ValueError(
                f"{local_gates_path} {cell_key}: local cell must emit inv_first_independent=true"
            )
        peak = metrics.get("max_rank_peak_live_bytes")
        if isinstance(peak, bool) or not isinstance(peak, int) or peak <= 0:
            raise ValueError(
                f"{local_gates_path} {cell_key}: max_rank_peak_live_bytes={peak!r} must be > 0"
            )
        for tf in ("transport_fwd_by_rank", "transport_inv_by_rank"):
            tvec = _require_nonneg_int_vec(f"{local_gates_path} {cell_key}", tf, metrics.get(tf), 1)
            if tvec != [0]:
                raise ValueError(f"{local_gates_path} {cell_key}: {tf}={tvec} must be [0]")
        vals: dict[str, int] = {}
        for ck_field, bk_field in window_call_byte_pairs:
            cvec = _require_nonneg_int_vec(
                f"{local_gates_path} {cell_key}", ck_field, metrics.get(ck_field), 1
            )
            bvec = _require_nonneg_int_vec(
                f"{local_gates_path} {cell_key}", bk_field, metrics.get(bk_field), 1
            )
            if (cvec[0] == 0) != (bvec[0] == 0):
                raise ValueError(
                    f"{local_gates_path} {cell_key}: contradictory {ck_field}={cvec} vs {bk_field}={bvec}"
                )
            vals[ck_field] = cvec[0]
            vals[bk_field] = bvec[0]
            if fam not in nd_fams and (cvec != [0] or bvec != [0]):
                raise ValueError(
                    f"{local_gates_path} {cell_key}: local zero-allocation gate violated on {ck_field}={cvec}, {bk_field}={bvec}"
                )
        if fam in nd_fams:
            gkey = (parts[0], parts[1], parts[2], parts[3], parts[7], parts[8], parts[9])
            series = {
                "fwd_steady": vals["fwd_steady_by_rank"],
                "pfi_steady": vals["post_fwd_inv_steady_by_rank"],
                "inv_steady": vals["inv_steady_by_rank"],
                "pif_steady": vals["post_inv_fwd_steady_by_rank"],
                "fwd_warmup": vals["fwd_first_by_rank"] - vals["fwd_steady_by_rank"],
                "pfi_warmup": vals["post_fwd_inv_first_by_rank"] - vals["post_fwd_inv_steady_by_rank"],
                "inv_warmup": vals["inv_first_by_rank"] - vals["inv_steady_by_rank"],
                "pif_warmup": vals["post_inv_fwd_first_by_rank"] - vals["post_inv_fwd_steady_by_rank"],
                "fwd_steady_b": vals["fwd_steady_bytes_by_rank"],
                "pfi_steady_b": vals["post_fwd_inv_steady_bytes_by_rank"],
                "inv_steady_b": vals["inv_steady_bytes_by_rank"],
                "pif_steady_b": vals["post_inv_fwd_steady_bytes_by_rank"],
                "fwd_warmup_b": vals["fwd_first_bytes_by_rank"] - vals["fwd_steady_bytes_by_rank"],
                "pfi_warmup_b": vals["post_fwd_inv_first_bytes_by_rank"] - vals["post_fwd_inv_steady_bytes_by_rank"],
                "inv_warmup_b": vals["inv_first_bytes_by_rank"] - vals["inv_steady_bytes_by_rank"],
                "pif_warmup_b": vals["post_inv_fwd_first_bytes_by_rank"] - vals["post_inv_fwd_steady_bytes_by_rank"],
            }
            nd_groups.setdefault(gkey, []).append((f"{parts[4]}x{parts[5]}x{parts[6]}", series))
    for gkey, entries in sorted(nd_groups.items()):
        if len(entries) < 2:
            raise ValueError(
                f"{local_gates_path} {gkey}: expected >=2 shapes for ND shape-scaling check, got {[e[0] for e in entries]}"
            )
        for skey in entries[0][1]:
            svals = [e[1][skey] for e in entries]
            if max(svals) - min(svals) != 0:
                raise ValueError(
                    f"{local_gates_path} {gkey}: local ND shape-scaling regression on {skey}={svals}"
                )
    if nd_fams and not nd_groups:
        raise ValueError(
            f"{local_gates_path}: expected ND candidate cells for {sorted(nd_fams)}, found none"
        )
    return set(cells)


def _validate_single_dist_payload(
    label: str,
    payload: dict,
    *,
    expected_commit: str,
    ranks: int,
    require_inplace_false: bool = True,
    required_inplace_indep_families: set[str] | None = None,
) -> dict[str, tuple]:
    if not re.fullmatch(r"[0-9a-f]{40}", expected_commit):
        raise ValueError(f"{label}: expected_commit={expected_commit!r} must be 40-hex")
    if payload.get("library_commit") != expected_commit:
        raise ValueError(
            f"{label}: raw JSON library_commit={payload.get('library_commit')!r} != expected {expected_commit!r}"
        )
    if payload.get("library_dirty") is not False:
        raise ValueError(f"{label}: raw JSON library_dirty={payload.get('library_dirty')!r} != false")
    cells = payload.get("cells")
    if not isinstance(cells, dict) or not cells:
        raise ValueError(f"{label}: missing non-empty 'cells' mapping")

    parsed: dict[str, tuple] = {}
    shape_groups: dict[tuple[str, ...], list[tuple]] = {}
    for cell_key, m in sorted(cells.items()):
        if not isinstance(m, dict):
            raise ValueError(f"{label} {cell_key}: expected JSON object")
        parts = cell_key.split("/")
        if len(parts) != 10 or int(parts[9]) != ranks or parts[0].startswith("local-"):
            raise ValueError(f"{label} {cell_key}: unexpected distributed cell key for {ranks} ranks")
        fam = parts[1]
        for tf in ("plan_ms", "first_exec_ms"):
            tv = m.get(tf)
            if isinstance(tv, bool) or not isinstance(tv, (int, float)) or not math.isfinite(float(tv)) or float(tv) < 0.0:
                raise ValueError(f"{label} {cell_key}: invalid {tf}={tv!r}")
        peak = m.get("max_rank_peak_live_bytes")
        if isinstance(peak, bool) or not isinstance(peak, int) or peak <= 0:
            raise ValueError(f"{label} {cell_key}: max_rank_peak_live_bytes={peak!r} must be > 0")

        f_first = _require_nonneg_int_vec(f"{label} {cell_key}", "fwd_first_by_rank", m.get("fwd_first_by_rank"), ranks)
        f_steady = _require_nonneg_int_vec(f"{label} {cell_key}", "fwd_steady_by_rank", m.get("fwd_steady_by_rank"), ranks)
        pfi_first = _require_nonneg_int_vec(f"{label} {cell_key}", "post_fwd_inv_first_by_rank", m.get("post_fwd_inv_first_by_rank"), ranks)
        pfi_steady = _require_nonneg_int_vec(f"{label} {cell_key}", "post_fwd_inv_steady_by_rank", m.get("post_fwd_inv_steady_by_rank"), ranks)
        i_steady = _require_nonneg_int_vec(f"{label} {cell_key}", "inv_steady_by_rank", m.get("inv_steady_by_rank"), ranks)
        f_first_b = _require_nonneg_int_vec(f"{label} {cell_key}", "fwd_first_bytes_by_rank", m.get("fwd_first_bytes_by_rank"), ranks)
        f_steady_b = _require_nonneg_int_vec(f"{label} {cell_key}", "fwd_steady_bytes_by_rank", m.get("fwd_steady_bytes_by_rank"), ranks)
        pfi_first_b = _require_nonneg_int_vec(f"{label} {cell_key}", "post_fwd_inv_first_bytes_by_rank", m.get("post_fwd_inv_first_bytes_by_rank"), ranks)
        pfi_steady_b = _require_nonneg_int_vec(f"{label} {cell_key}", "post_fwd_inv_steady_bytes_by_rank", m.get("post_fwd_inv_steady_bytes_by_rank"), ranks)
        i_steady_b = _require_nonneg_int_vec(f"{label} {cell_key}", "inv_steady_bytes_by_rank", m.get("inv_steady_bytes_by_rank"), ranks)
        t_fwd = _require_nonneg_int_vec(f"{label} {cell_key}", "transport_fwd_by_rank", m.get("transport_fwd_by_rank"), ranks)
        t_inv = _require_nonneg_int_vec(f"{label} {cell_key}", "transport_inv_by_rank", m.get("transport_inv_by_rank"), ranks)

        inv_indep = m.get("inv_first_independent")
        if not isinstance(inv_indep, bool):
            raise ValueError(f"{label} {cell_key}: inv_first_independent={inv_indep!r} must be bool")

        window_pairs = [
            ("fwd_first", f_first, f_first_b),
            ("fwd_steady", f_steady, f_steady_b),
            ("post_fwd_inv_first", pfi_first, pfi_first_b),
            ("post_fwd_inv_steady", pfi_steady, pfi_steady_b),
            ("inv_steady", i_steady, i_steady_b),
        ]
        req_this_inplace_true = ("_inplace_" in fam) and (
            fam in (required_inplace_indep_families or set())
        )
        if "_inplace_" in fam and not req_this_inplace_true and (require_inplace_false or inv_indep is False):
            if inv_indep is not False:
                raise ValueError(
                    f"{label} {cell_key}: stateful *_inplace_* family must emit inv_first_independent=false, got {inv_indep!r}"
                )
            for null_k in (
                "inv_first_by_rank",
                "post_inv_fwd_first_by_rank",
                "post_inv_fwd_steady_by_rank",
                "inv_first_bytes_by_rank",
                "post_inv_fwd_first_bytes_by_rank",
                "post_inv_fwd_steady_bytes_by_rank",
            ):
                if m.get(null_k) is not None:
                    raise ValueError(
                        f"{label} {cell_key}: stateful *_inplace_* family must emit {null_k}=null, got {m.get(null_k)!r}"
                    )
            eff_pif_steady = f_steady
            eff_pif_steady_b = f_steady_b
        else:
            if inv_indep is not True:
                raise ValueError(
                    f"{label} {cell_key}: family {fam!r} must emit inv_first_independent=true, got {inv_indep!r}"
                )
            i_first = _require_nonneg_int_vec(f"{label} {cell_key}", "inv_first_by_rank", m.get("inv_first_by_rank"), ranks)
            pif_first = _require_nonneg_int_vec(f"{label} {cell_key}", "post_inv_fwd_first_by_rank", m.get("post_inv_fwd_first_by_rank"), ranks)
            pif_steady = _require_nonneg_int_vec(f"{label} {cell_key}", "post_inv_fwd_steady_by_rank", m.get("post_inv_fwd_steady_by_rank"), ranks)
            i_first_b = _require_nonneg_int_vec(f"{label} {cell_key}", "inv_first_bytes_by_rank", m.get("inv_first_bytes_by_rank"), ranks)
            pif_first_b = _require_nonneg_int_vec(f"{label} {cell_key}", "post_inv_fwd_first_bytes_by_rank", m.get("post_inv_fwd_first_bytes_by_rank"), ranks)
            pif_steady_b = _require_nonneg_int_vec(f"{label} {cell_key}", "post_inv_fwd_steady_bytes_by_rank", m.get("post_inv_fwd_steady_bytes_by_rank"), ranks)
            if i_first != i_steady or i_first_b != i_steady_b:
                raise ValueError(
                    f"{label} {cell_key}: inverse-first warmup regression: first=({i_first}, {i_first_b}) != steady=({i_steady}, {i_steady_b})"
                )
            if pif_first != pif_steady or pif_first_b != pif_steady_b:
                raise ValueError(
                    f"{label} {cell_key}: post-inverse forward warmup regression: first=({pif_first}, {pif_first_b}) != steady=({pif_steady}, {pif_steady_b})"
                )
            window_pairs.extend(
                [
                    ("inv_first", i_first, i_first_b),
                    ("post_inv_fwd_first", pif_first, pif_first_b),
                    ("post_inv_fwd_steady", pif_steady, pif_steady_b),
                ]
            )
            eff_pif_steady = pif_steady
            eff_pif_steady_b = pif_steady_b

        if f_first != f_steady or f_first_b != f_steady_b:
            raise ValueError(
                f"{label} {cell_key}: forward-first warmup regression: first=({f_first}, {f_first_b}) != steady=({f_steady}, {f_steady_b})"
            )
        if pfi_first != pfi_steady or pfi_first_b != pfi_steady_b:
            raise ValueError(
                f"{label} {cell_key}: post-forward inverse warmup regression: first=({pfi_first}, {pfi_first_b}) != steady=({pfi_steady}, {pfi_steady_b})"
            )
        for wname, cvec, bvec in window_pairs:
            for r in range(ranks):
                if (cvec[r] == 0) != (bvec[r] == 0):
                    raise ValueError(
                        f"{label} {cell_key} {wname} rank {r}: contradictory calls={cvec[r]} vs bytes={bvec[r]}"
                    )
        for r in range(ranks):
            if (
                f_steady[r] < t_fwd[r]
                or eff_pif_steady[r] < t_fwd[r]
                or pfi_steady[r] < t_inv[r]
                or i_steady[r] < t_inv[r]
            ):
                raise ValueError(
                    f"{label} {cell_key} rank {r}: steady < transport"
                )
        nt_fwd = [f_steady[r] - t_fwd[r] for r in range(ranks)]
        nt_pfi = [pfi_steady[r] - t_inv[r] for r in range(ranks)]
        nt_inv = [i_steady[r] - t_inv[r] for r in range(ranks)]
        nt_pif = [eff_pif_steady[r] - t_fwd[r] for r in range(ranks)]
        rec = (
            f_steady,
            pfi_steady,
            i_steady,
            eff_pif_steady,
            f_steady_b,
            pfi_steady_b,
            i_steady_b,
            eff_pif_steady_b,
            nt_fwd,
            nt_pfi,
            nt_inv,
            nt_pif,
            peak,
            inv_indep,
        )
        parsed[cell_key] = rec
        gkey = (parts[0], parts[1], parts[2], parts[3], parts[7], parts[8], parts[9])
        shape_groups.setdefault(gkey, []).append((f"{parts[4]}x{parts[5]}x{parts[6]}", rec))

    for gkey, entries in sorted(shape_groups.items()):
        if len(entries) < 2:
            raise ValueError(
                f"{label} {gkey}: expected >=2 shapes for shape-scaling verification, got {[e[0] for e in entries]}"
            )
        for r in range(ranks):
            for s_idx in range(12):
                vals = [e[1][s_idx][r] for e in entries]
                if max(vals) - min(vals) != 0:
                    raise ValueError(
                        f"{label} {gkey} rank {r}: non-zero shape scaling on series {s_idx}: {vals}"
                    )
    return parsed


def verify_live_dist_gates_pair(
    t0_path: pathlib.Path,
    cand_path: pathlib.Path,
    *,
    expected_t0_commit: str = T0_DEFAULT_SHA,
    expected_cand_commit: str,
    ranks: int = 4,
    expected_cells: int = 4,
    max_peak_ratio: float = 1.02,
    require_cand_inplace_false: bool = True,
    required_cand_inplace_indep_families: set[str] | None = None,
) -> None:
    if expected_cand_commit == expected_t0_commit:
        raise ValueError("expected_cand_commit must differ from expected_t0_commit")
    t0_payload = json.loads(t0_path.read_text(encoding="utf-8"))
    cand_payload = json.loads(cand_path.read_text(encoding="utf-8"))
    t0_parsed = _validate_single_dist_payload(
        "t0-dist",
        t0_payload,
        expected_commit=expected_t0_commit,
        ranks=ranks,
        require_inplace_false=True,
    )
    cand_parsed = _validate_single_dist_payload(
        "cand-dist",
        cand_payload,
        expected_commit=expected_cand_commit,
        ranks=ranks,
        require_inplace_false=require_cand_inplace_false,
        required_inplace_indep_families=required_cand_inplace_indep_families,
    )
    if len(t0_parsed) != expected_cells or set(t0_parsed) != set(cand_parsed):
        raise ValueError(
            f"cell set mismatch between T0 ({sorted(t0_parsed)}) and candidate ({sorted(cand_parsed)})"
        )
    for cell_key in sorted(t0_parsed):
        bt = t0_parsed[cell_key]
        ct = cand_parsed[cell_key]
        if bt[13] and not ct[13]:
            raise ValueError(f"{cell_key}: inv_first_independent dropped from true to false")
        for s_idx in range(12):
            for r in range(ranks):
                if ct[s_idx][r] > bt[s_idx][r]:
                    raise ValueError(
                        f"{cell_key} rank {r} series {s_idx}: candidate {ct[s_idx][r]} > T0 {bt[s_idx][r]}"
                    )
        if ct[12] > max_peak_ratio * bt[12]:
            raise ValueError(
                f"{cell_key}: candidate peak live bytes {ct[12]} > {max_peak_ratio} * T0 {bt[12]}"
            )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--t0-local-gates", help="Path to T0 local gates.json to check zero allocations")
    ap.add_argument(
        "--cand-local-gates",
        help="Path to non-T0 candidate local gates.json to check 1D/transpose zero allocations and ND shape-scaling",
    )
    ap.add_argument("--t0-dist-gates", help="Path to raw T0 distributed pbench gates JSON")
    ap.add_argument("--cand-dist-gates", help="Path to raw non-T0 distributed pbench gates JSON")
    ap.add_argument("--expected-t0-commit", default=T0_DEFAULT_SHA)
    ap.add_argument("--expected-cand-commit", help="40-hex expected non-T0 library_commit")
    ap.add_argument("--ranks", type=int, default=4)
    ap.add_argument("--expected-dist-cells", type=int, default=4)
    ap.add_argument(
        "--gates-yaml",
        help="Optional benchmarks/t0-gates.yaml path for post-T0 local ND and distributed inplace policies",
    )
    ap.add_argument(
        "--local-suite-yaml",
        help="Optional benchmarks/suites/pencil-local.yaml path for exact declared local cell-set check",
    )
    ap.add_argument(
        "--allow-cand-inplace-true",
        action="store_true",
        help="Allow migrated post-T0 candidate *_inplace_* cells to emit inv_first_independent=true",
    )
    args = ap.parse_args(argv)

    if not args.t0_local_gates and not args.cand_local_gates and not args.t0_dist_gates:
        sys.exit("ERROR: specify --t0-local-gates, --cand-local-gates, and/or --t0-dist-gates")
    try:
        req_cand_indep_fams: set[str] = set()
        nd_cand_fams: set[str] = {"c2c_nd_inplace"}
        if args.gates_yaml:
            import yaml  # optional when --gates-yaml is passed

            gdoc = yaml.safe_load(pathlib.Path(args.gates_yaml).read_text(encoding="utf-8"))
            if isinstance(gdoc, dict):
                th = gdoc.get("thresholds") or {}
                if isinstance(th, dict):
                    pol = th.get("distributed_inplace_independent_inv_first") or {}
                    if isinstance(pol, dict):
                        req_cand_indep_fams = {str(k) for k in pol}
                    if "local_nd_candidate_families" in th:
                        nd_cand_fams = {str(x) for x in (th.get("local_nd_candidate_families") or [])}
        decl_req_local_keys: set[str] | None = None
        if args.t0_local_gates or args.cand_local_gates:
            canonical_suite = (
                pathlib.Path(__file__).resolve().parent.parent
                / "benchmarks"
                / "suites"
                / "pencil-local.yaml"
            )
            if not canonical_suite.is_file():
                sys.exit(f"ERROR: canonical local suite declaration not found at {canonical_suite}")
            canonical_keys = _declared_local_cell_keys_from_suite(canonical_suite)
            if len(canonical_keys) != 176:
                sys.exit(
                    f"ERROR: canonical local suite {canonical_suite} declared {len(canonical_keys)} cells, expected 176"
                )
            if args.local_suite_yaml:
                override_suite = pathlib.Path(args.local_suite_yaml)
                if not override_suite.is_file():
                    sys.exit(f"ERROR: --local-suite-yaml not found at {override_suite}")
                override_keys = _declared_local_cell_keys_from_suite(override_suite)
                if override_keys != canonical_keys:
                    sys.exit(
                        f"ERROR: --local-suite-yaml {override_suite} cell set ({len(override_keys)} cells) "
                        f"does not match canonical {canonical_suite} (176 cells)"
                    )
            if args.gates_yaml:
                sibling_suite = (
                    pathlib.Path(args.gates_yaml).resolve().parent / "suites" / "pencil-local.yaml"
                )
                if sibling_suite.is_file():
                    sibling_keys = _declared_local_cell_keys_from_suite(sibling_suite)
                    if sibling_keys != canonical_keys:
                        sys.exit(
                            f"ERROR: sibling local suite {sibling_suite} cell set ({len(sibling_keys)} cells) "
                            f"does not match canonical {canonical_suite} (176 cells)"
                        )
            decl_req_local_keys = canonical_keys
        t0_local_keys: set[str] | None = None
        if args.t0_local_gates:
            t0_local_keys = verify_t0_local_zero_alloc_gates(
                pathlib.Path(args.t0_local_gates),
                expected_t0_commit=args.expected_t0_commit,
                expected_cells=len(decl_req_local_keys) if decl_req_local_keys is not None else 176,
                expected_cell_keys=decl_req_local_keys,
            )
            print(
                f"verified 0 allocations across all {len(t0_local_keys)} T0 local gate cells ({args.expected_t0_commit[:12]})"
            )
        if args.cand_local_gates:
            if not args.expected_cand_commit:
                sys.exit("ERROR: --cand-local-gates requires --expected-cand-commit")
            want_keys = decl_req_local_keys if decl_req_local_keys is not None else t0_local_keys
            cand_keys = verify_local_policy_gates(
                pathlib.Path(args.cand_local_gates),
                expected_commit=args.expected_cand_commit,
                nd_candidate_families=nd_cand_fams,
                expected_cells=len(want_keys) if want_keys is not None else 176,
                expected_cell_keys=want_keys,
            )
            print(
                f"verified candidate local allocation gates across all {len(cand_keys)} local cells ({args.expected_cand_commit[:12]})"
            )
        if args.t0_dist_gates or args.cand_dist_gates:
            if not (args.t0_dist_gates and args.cand_dist_gates and args.expected_cand_commit):
                sys.exit(
                    "ERROR: --t0-dist-gates requires --cand-dist-gates and --expected-cand-commit"
                )
            verify_live_dist_gates_pair(
                pathlib.Path(args.t0_dist_gates),
                pathlib.Path(args.cand_dist_gates),
                expected_t0_commit=args.expected_t0_commit,
                expected_cand_commit=args.expected_cand_commit,
                ranks=args.ranks,
                expected_cells=args.expected_dist_cells,
                require_cand_inplace_false=not bool(args.allow_cand_inplace_true),
                required_cand_inplace_indep_families=req_cand_indep_fams,
            )
            print(
                f"verified {args.ranks}-rank MPI gates parity between T0 ({args.expected_t0_commit[:12]}) "
                f"and non-T0 ({args.expected_cand_commit[:12]})"
            )
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
