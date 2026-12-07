#!/usr/bin/env python3
"""Evaluate predeclared `T0` noise, allocation, peak-memory, and runtime gates (`#232`).

Exit codes:
  0: VERDICT: PASS (all noise, comparability, coverage, allocation, peak-live-byte, and runtime gates hold)
  1: VERDICT: FAIL (manifest/provenance/guard/power/suite mismatch, failed process set, coverage loss, or regression)
  2: VERDICT: INCONCLUSIVE (one or more baseline or candidate cells exceeded `max_relative_half_iqr`;
     noisy runs are disqualified wholesale without cherry-picking cells)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import pathlib
import re
import statistics
import sys

import yaml
from campaign_toolkit import timing_evidence


def relative_half_iqr(values: list[float]) -> float:
    if len(values) < 2:
        raise ValueError("need at least 2 samples to compute relative half-IQR")
    med = statistics.median(values)
    if med <= 0.0:
        raise ValueError(f"non-positive median {med}")
    q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return (q3 - q1) / (2.0 * med)


def canonical_key(base_tuple: tuple[str, ...]) -> str:
    return "/".join(base_tuple)


def shape_mnk(shape: str, family: str) -> tuple[str, str, str]:
    dims = str(shape).split("x")
    if len(dims) == 1:
        m = n = dims[0]
        k = m if family == "gemm" else ""
    elif len(dims) == 2:
        m, n = dims
        k = ""
    else:
        m, k, n = dims
    return m, n, k


def declared_suite_cells(repo_root: pathlib.Path, suite_id: str) -> set[tuple[str, ...]]:
    suite_path = repo_root / "benchmarks" / "suites" / f"{suite_id}.yaml"
    if not suite_path.is_file():
        raise ValueError(f"declared suite file not found: {suite_path}")
    suite = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    groups = suite.get("family_groups") or {}
    expected: set[tuple[str, ...]] = set()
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
                m, n, k = shape_mnk(str(shape), fam)
                expected.add(
                    (str(pop["regime"]), fam, dt, order, m, n, k, str(batch), eng, thr)
                )
    return expected


def declared_minimum_priming_ms(repo_root: pathlib.Path) -> int:
    camp_path = repo_root / "benchmarks" / "campaign.yaml"
    if not camp_path.is_file():
        return 250
    camp = yaml.safe_load(camp_path.read_text(encoding="utf-8"))
    return int((camp.get("timing") or {}).get("prime_ms", 250))


def validate_host_guards_and_power(
    label: str,
    run_dir: pathlib.Path,
    manifest: dict,
    min_declared_prime_ms: int,
) -> None:
    if (manifest.get("run_spec") or {}).get("covers_declared_suite") is not True:
        raise ValueError(f"{label}: run_spec.covers_declared_suite must be true (partial runs rejected)")

    threads_cfg = manifest.get("threads") or {}
    if threads_cfg.get("pinned") is not True:
        raise ValueError(f"{label}: threads.pinned must be true")
    alloc = threads_cfg.get("allocation")
    if not isinstance(alloc, dict) or alloc.get("ok") is not True:
        raise ValueError(f"{label}: threads.allocation must be present with ok=true")

    guards = manifest.get("guards")
    if not isinstance(guards, dict):
        raise ValueError(f"{label}: guards block missing from run.yaml")
    if guards.get("sibling_aware") is not True:
        raise ValueError(f"{label}: guards.sibling_aware must be true")
    max_busy_pct = guards.get("max_busy_percent")
    idle_sec = guards.get("idle_window_seconds")
    if not isinstance(max_busy_pct, (int, float)) or max_busy_pct > 5.0:
        raise ValueError(f"{label}: guards.max_busy_percent={max_busy_pct!r} exceeds 5.0% idle gate")
    if not isinstance(idle_sec, int) or idle_sec < 3:
        raise ValueError(f"{label}: guards.idle_window_seconds={idle_sec!r} < 3")
    guard_logs = guards.get("logs")
    v_files = [str(x) for x in (manifest.get("verification_files") or [])]
    r_files = [str(x) for x in (manifest.get("result_files") or [])]
    if len(set(v_files)) != len(v_files) or any(
        not re.fullmatch(r"verify-[A-Za-z0-9_.-]+\.csv", f) for f in v_files
    ):
        raise ValueError(
            f"{label}: verification_files must be distinct verify-*.csv basenames, got {v_files!r}"
        )
    if len(set(r_files)) != len(r_files) or any(
        not re.fullmatch(r"run\d+-[A-Za-z0-9_.-]+\.csv", f) for f in r_files
    ):
        raise ValueError(
            f"{label}: result_files must be distinct run<set>-*.csv basenames, got {r_files!r}"
        )
    v_stems = {pathlib.Path(f).stem for f in v_files}
    r_stems = {pathlib.Path(f).stem for f in r_files}
    if v_stems & r_stems:
        raise ValueError(
            f"{label}: verification_files and result_files share stem(s) {sorted(v_stems & r_stems)}"
        )
    expected_guards = sorted(f"{s}.guard" for s in (v_stems | r_stems))
    if (
        not isinstance(guard_logs, list)
        or len(guard_logs) != len(expected_guards)
        or sorted(str(x) for x in guard_logs) != expected_guards
    ):
        raise ValueError(
            f"{label}: guards.logs must match 1-to-1 <stem>.guard files for every verify/run CSV "
            f"(expected {expected_guards}, got {guard_logs!r})"
        )
    for gname in expected_guards:
        if pathlib.Path(gname).name != gname:
            raise ValueError(f"{label}: guard log {gname!r} must be a basename")
        gpath = run_dir / gname
        if not gpath.is_file():
            raise ValueError(f"{label}: missing guard log file {gpath}")
        gtext = gpath.read_text(encoding="utf-8", errors="replace")
        if "idle before and after" not in gtext:
            raise ValueError(f"{label}: guard log {gname} lacks 'idle before and after' witness")

    host = manifest.get("host") or {}
    power = host.get("power")
    if not isinstance(power, dict) or not power:
        raise ValueError(f"{label}: host.power block missing or empty in run.yaml")
    if power.get("intel_pstate_no_turbo") == "0" or power.get("cpufreq_boost") == "1":
        raise ValueError(f"{label}: CPU turbo/boost was enabled during measurement ({power})")
    if power.get("intel_pstate_no_turbo") != "1" and power.get("cpufreq_boost") != "0":
        raise ValueError(
            f"{label}: host.power must record an explicit turbo-off witness "
            f"(intel_pstate_no_turbo='1' or cpufreq_boost='0'), got {power}"
        )

    policy = manifest.get("timing_policy") or {}
    prime_ms = policy.get("minimum_untimed_priming_ms")
    if not isinstance(prime_ms, int) or prime_ms < min_declared_prime_ms:
        raise ValueError(
            f"{label}: timing_policy.minimum_untimed_priming_ms={prime_ms!r} "
            f"< declared {min_declared_prime_ms} ms"
        )


def load_run_dir(
    label: str,
    run_dir: pathlib.Path,
    repo_root: pathlib.Path,
) -> tuple[dict, dict[tuple[str, ...], list[list[float]]], dict[tuple[str, ...], str]]:
    manifest_path = run_dir / "run.yaml"
    if not manifest_path.is_file():
        raise ValueError(f"missing manifest: {manifest_path}")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    timing_evidence.validate(manifest, run_dir)

    if manifest.get("failed_cells"):
        raise ValueError(f"{run_dir}: run contains failed_cells={manifest['failed_cells']}")
    if (manifest.get("library") or {}).get("dirty") is not False:
        raise ValueError(f"{label}: library.dirty must be false")
    if (manifest.get("verification") or {}).get("grid"):
        raise ValueError(f"{label}: narrowed verification.grid is not permitted for T0 gates")

    min_prime_ms = declared_minimum_priming_ms(repo_root)
    validate_host_guards_and_power(label, run_dir, manifest, min_prime_ms)

    suite_id = str(manifest.get("suite_id") or "")
    declared_cells = declared_suite_cells(repo_root, suite_id)

    verified_status: dict[tuple[str, ...], str] = {}
    for vname in sorted(manifest.get("verification_files") or []):
        with (run_dir / vname).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("samples_ms"):
                    raise ValueError(f"{run_dir}/{vname}: verification row must not carry samples_ms")
                base_key = tuple(row.get(k, "") for k in timing_evidence.BASE)
                if base_key in verified_status:
                    raise ValueError(f"{run_dir}: duplicate verification cell {base_key}")
                verified_status[base_key] = row["status"]

    if set(verified_status) != declared_cells:
        missing_v = sorted(declared_cells - set(verified_status))
        extra_v = sorted(set(verified_status) - declared_cells)
        raise ValueError(
            f"{label}: verification census does not cover full declared suite {suite_id!r} "
            f"(missing={len(missing_v)}, extra={len(extra_v)})"
        )

    repetitions = int(manifest["timing_policy"]["repetitions"])
    expected_sets = int(manifest["run_spec"]["aa"])
    per_cell_sets: dict[tuple[str, ...], list[list[float]]] = {}
    cell_status: dict[tuple[str, ...], str] = {}

    for fname in sorted(manifest["result_files"]):
        with (run_dir / fname).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                base_key = tuple(row.get(k, "") for k in timing_evidence.BASE)
                status = row["status"]
                prev = cell_status.get(base_key)
                if prev is not None and prev != status:
                    raise ValueError(f"{run_dir}: inconsistent status for cell {base_key}")
                cell_status[base_key] = status
                if status == "ok":
                    vals = timing_evidence.samples(row, repetitions)
                    per_cell_sets.setdefault(base_key, []).append(vals)

    if set(cell_status) != declared_cells:
        missing = sorted(declared_cells - set(cell_status))
        extra = sorted(set(cell_status) - declared_cells)
        raise ValueError(
            f"{label}: run cell grid does not cover declared suite {suite_id!r} "
            f"(missing={len(missing)}, extra={len(extra)})"
        )
    if verified_status != cell_status:
        raise ValueError(f"{label}: verification census status does not match timed cell status")

    for base_key, st in sorted(cell_status.items()):
        if st == "ok":
            got_sets = len(per_cell_sets.get(base_key, []))
            if got_sets != expected_sets:
                raise ValueError(
                    f"{run_dir}: cell {base_key} has {got_sets} process set(s), expected {expected_sets}"
                )

    return manifest, per_cell_sets, cell_status


def load_and_verify_gates_file(
    label: str,
    run_dir: pathlib.Path,
    path: pathlib.Path,
    manifest: dict,
    cell_status: dict[tuple[str, ...], str],
) -> tuple[dict, dict[str, dict]]:
    if not path.is_file():
        raise ValueError(f"missing {label} gates JSON: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("suite_id") != manifest.get("suite_id"):
        raise ValueError(
            f"{label} gates.json suite_id={payload.get('suite_id')!r} != run.yaml {manifest.get('suite_id')!r}"
        )
    if payload.get("library_dirty") is not False:
        raise ValueError(f"{label} gates.json library_dirty must be false")
    if payload.get("build_profile") != "release":
        raise ValueError(
            f"{label} gates.json build_profile={payload.get('build_profile')!r} != 'release'"
        )
    if not isinstance(payload.get("build_rustc"), str) or payload.get("build_rustc") in ("", "unknown"):
        raise ValueError(f"{label} gates.json missing valid build_rustc")
    tc_rustc = str(((manifest.get("build") or {}).get("toolchain") or {}).get("rustc") or "")
    tc_first_line = tc_rustc.splitlines()[0].strip() if tc_rustc.strip() else ""
    if tc_first_line != payload["build_rustc"]:
        raise ValueError(
            f"{label}: run.yaml build.toolchain.rustc first line {tc_first_line!r} "
            f"!= gates.json build_rustc {payload['build_rustc']!r}"
        )
    if not isinstance(payload.get("mpi_library_version"), str) or payload.get("mpi_library_version") in (
        "",
        "unknown",
    ):
        raise ValueError(f"{label} gates.json missing valid mpi_library_version")
    mpi_sha = str(payload.get("mpi_library_sha256") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", mpi_sha):
        raise ValueError(f"{label} gates.json missing valid 64-hex mpi_library_sha256")
    fftw_avail = payload.get("fftw_available")
    if not isinstance(fftw_avail, bool):
        raise ValueError(f"{label} gates.json missing boolean fftw_available")
    f64_ver = payload.get("fftw_f64_version")
    f64_sha = str(payload.get("fftw_f64_sha256") or "")
    f32_ver = payload.get("fftw_f32_version")
    f32_sha = str(payload.get("fftw_f32_sha256") or "")
    if not isinstance(f64_ver, str) or not f64_ver or not isinstance(f32_ver, str) or not f32_ver:
        raise ValueError(f"{label} gates.json missing fftw_f64_version or fftw_f32_version")
    for prec, ver, sha in (("f64", f64_ver, f64_sha), ("f32", f32_ver, f32_sha)):
        if ver == "unavailable":
            if sha != "unavailable":
                raise ValueError(
                    f"{label} gates.json fftw_{prec}_version=unavailable inconsistent with sha={sha!r}"
                )
        elif not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError(f"{label} gates.json missing valid 64-hex fftw_{prec}_sha256")
    both_loaded = f64_ver != "unavailable" and f32_ver != "unavailable"
    if fftw_avail != both_loaded:
        raise ValueError(
            f"{label} gates.json fftw_available={fftw_avail} inconsistent with per-precision "
            f"versions ({f64_ver!r}, {f32_ver!r})"
        )
    want_commit = (manifest.get("library") or {}).get("commit")
    if payload.get("library_commit") != want_commit:
        raise ValueError(
            f"{label} gates.json library_commit={payload.get('library_commit')!r} != run.yaml {want_commit!r}"
        )
    want_sha = (manifest.get("binary") or {}).get("sha256")
    if payload.get("binary_sha256") != want_sha:
        raise ValueError(
            f"{label} gates.json binary_sha256={payload.get('binary_sha256')!r} != run.yaml {want_sha!r}"
        )

    binfo_path = run_dir / "binary-info.txt"
    if not binfo_path.is_file():
        raise ValueError(f"{label}: missing timed binary-info.txt at {binfo_path}")
    binfo_kv: dict[str, str] = {}
    for line in binfo_path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            binfo_kv[k.strip()] = v.strip()
    expected_binfo = {
        "pencil.commit": str(want_commit),
        "pencil.dirty": "false",
        "build.profile": "release",
        "build.rustc": payload["build_rustc"],
        "mpi.library_version": payload["mpi_library_version"],
        "mpi.library_sha256": mpi_sha,
        "fftw.available": "true" if fftw_avail else "false",
        "fftw.f64_version": f64_ver,
        "fftw.f64_sha256": f64_sha,
        "fftw.f32_version": f32_ver,
        "fftw.f32_sha256": f32_sha,
    }
    for k, want_v in expected_binfo.items():
        if binfo_kv.get(k) != want_v:
            raise ValueError(
                f"{label}: binary-info.txt {k}={binfo_kv.get(k)!r} != gates.json {want_v!r}"
            )

    elf_sha = str(payload.get("pbench_elf_sha256") or "")
    lock_sha = str(payload.get("resolved_lock_sha256") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", elf_sha):
        raise ValueError(f"{label} gates.json missing valid 64-hex pbench_elf_sha256")
    if not re.fullmatch(r"[0-9a-f]{64}", lock_sha):
        raise ValueError(f"{label} gates.json missing valid 64-hex resolved_lock_sha256")

    archived_launcher = run_dir / "pbench-launch"
    if not archived_launcher.is_file():
        raise ValueError(f"{label}: missing archived launcher {archived_launcher}")
    archived_sha = hashlib.sha256(archived_launcher.read_bytes()).hexdigest()
    if archived_sha != want_sha:
        raise ValueError(
            f"{label}: archived pbench-launch sha256={archived_sha} != run.yaml binary.sha256={want_sha}"
        )
    launcher_text = archived_launcher.read_text(encoding="utf-8", errors="replace")
    if f'EXPECTED_ELF_SHA="{elf_sha}"' not in launcher_text:
        raise ValueError(
            f"{label}: gates.json pbench_elf_sha256={elf_sha} does not match archived pbench-launch EXPECTED_ELF_SHA"
        )
    if f'EXPECTED_LOCK_SHA="{lock_sha}"' not in launcher_text:
        raise ValueError(
            f"{label}: gates.json resolved_lock_sha256={lock_sha} does not match archived pbench-launch EXPECTED_LOCK_SHA"
        )

    archived_lock = run_dir / "Cargo.lock.resolved"
    if not archived_lock.is_file():
        raise ValueError(f"{label}: missing archived lockfile {archived_lock}")
    if hashlib.sha256(archived_lock.read_bytes()).hexdigest() != lock_sha:
        raise ValueError(f"{label}: archived Cargo.lock.resolved SHA-256 mismatch")

    cells = payload.get("cells")
    if not isinstance(cells, dict) or not cells:
        raise ValueError(f"{path}: expected non-empty 'cells' mapping")

    expected_ok_keys = {canonical_key(k) for k, st in cell_status.items() if st == "ok"}
    actual_keys = set(cells)
    if actual_keys != expected_ok_keys:
        missing = sorted(expected_ok_keys - actual_keys)
        extra = sorted(actual_keys - expected_ok_keys)
        raise ValueError(
            f"{label} gates.json cell set mismatch against run.yaml ok cells "
            f"(missing={missing[:3]}, extra={extra[:3]})"
        )
    return payload, cells


def check_comparability(
    base_manifest: dict,
    cand_manifest: dict,
    base_gates_meta: dict,
    cand_gates_meta: dict,
    expected_t0_sha: str,
) -> list[str]:
    errs: list[str] = []
    base_commit = (base_manifest.get("library") or {}).get("commit")
    if base_commit != expected_t0_sha:
        errs.append(f"baseline library.commit={base_commit!r} != T0 {expected_t0_sha!r}")
    for field in ("suite_id", "target_profile"):
        if base_manifest.get(field) != cand_manifest.get(field):
            errs.append(
                f"{field} mismatch: {base_manifest.get(field)!r} vs {cand_manifest.get(field)!r}"
            )
    for hfield in ("hostname", "cpu", "arch", "logical_cpus", "l3", "numa", "power"):
        bv = (base_manifest.get("host") or {}).get(hfield)
        cv = (cand_manifest.get("host") or {}).get(hfield)
        if bv != cv:
            errs.append(f"host.{hfield} mismatch: {bv!r} vs {cv!r}")
    base_tc = (base_manifest.get("build") or {}).get("toolchain")
    cand_tc = (cand_manifest.get("build") or {}).get("toolchain")
    if base_tc != cand_tc:
        errs.append(f"build.toolchain mismatch: {base_tc!r} vs {cand_tc!r}")
    for gmeta in (
        "build_profile",
        "build_rustc",
        "mpi_library_version",
        "mpi_library_sha256",
        "fftw_available",
        "fftw_f64_version",
        "fftw_f64_sha256",
        "fftw_f32_version",
        "fftw_f32_sha256",
    ):
        if base_gates_meta.get(gmeta) != cand_gates_meta.get(gmeta):
            errs.append(
                f"gates.{gmeta} mismatch: {base_gates_meta.get(gmeta)!r} vs {cand_gates_meta.get(gmeta)!r}"
            )
    for tfield in ("counts", "cpu_sets", "pinned"):
        bv = (base_manifest.get("threads") or {}).get(tfield)
        cv = (cand_manifest.get("threads") or {}).get(tfield)
        if bv != cv:
            errs.append(f"threads.{tfield} mismatch: {bv!r} vs {cv!r}")
    for gfield in ("idle_window_seconds", "max_busy_percent", "sibling_aware"):
        bv = (base_manifest.get("guards") or {}).get(gfield)
        cv = (cand_manifest.get("guards") or {}).get(gfield)
        if bv != cv:
            errs.append(f"guards.{gfield} mismatch: {bv!r} vs {cv!r}")
    for pfield in ("statistic", "repetitions", "minimum_untimed_priming_ms", "row_rotation_step"):
        bv = (base_manifest.get("timing_policy") or {}).get(pfield)
        cv = (cand_manifest.get("timing_policy") or {}).get(pfield)
        if bv != cv:
            errs.append(f"timing_policy.{pfield} mismatch: {bv!r} vs {cv!r}")
    for sfield in ("aa", "dtypes", "engines"):
        bv = (base_manifest.get("run_spec") or {}).get(sfield)
        cv = (cand_manifest.get("run_spec") or {}).get(sfield)
        if bv != cv:
            errs.append(f"run_spec.{sfield} mismatch: {bv!r} vs {cv!r}")
    return errs


def check_noise(
    label: str,
    manifest: dict,
    per_cell_sets: dict[tuple[str, ...], list[list[float]]],
    noise_cfg: dict,
) -> list[str]:
    max_rel = float(noise_cfg["max_relative_half_iqr"])
    min_samples = int(noise_cfg["min_samples_per_process"])
    min_sets = int(noise_cfg["min_process_sets"])

    reps = int(manifest["timing_policy"]["repetitions"])
    sets = int(manifest["run_spec"]["aa"])
    if reps < min_samples:
        raise ValueError(f"{label}: repetitions={reps} < min_samples_per_process={min_samples}")
    if sets < min_sets:
        raise ValueError(f"{label}: aa={sets} < min_process_sets={min_sets}")

    noisy: list[str] = []
    for key in sorted(per_cell_sets):
        sample_lists = per_cell_sets[key]
        for set_idx, vals in enumerate(sample_lists):
            r_hiqr = relative_half_iqr(vals)
            if r_hiqr > max_rel:
                noisy.append(
                    f"{label} set{set_idx} {canonical_key(key)}: relative_half_iqr={r_hiqr:.4f} > {max_rel:.4f}"
                )
        set_medians = [statistics.median(vals) for vals in sample_lists]
        med_of_meds = statistics.median(set_medians)
        cross_spread = (max(set_medians) - min(set_medians)) / (2.0 * med_of_meds)
        if cross_spread > max_rel:
            noisy.append(
                f"{label} cross-set {canonical_key(key)}: half_range_over_median={cross_spread:.4f} > {max_rel:.4f}"
            )
    return noisy


def parse_nonneg_int(cell_key: str, field: str, raw: object) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"{cell_key}: {field}={raw!r} must be a non-negative integer")
    return int(raw)


def parse_rank_vec(cell_key: str, field: str, raw: object, expected_ranks: int) -> list[int]:
    if (
        not isinstance(raw, list)
        or len(raw) != expected_ranks
        or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in raw)
    ):
        raise ValueError(
            f"{cell_key}: {field}={raw!r} must be a non-negative integer list of length {expected_ranks}"
        )
    return [int(x) for x in raw]


def check_intrinsic_allocations(
    label: str,
    gates_cells: dict[str, dict],
    thresh: dict,
) -> tuple[list[str], dict[str, tuple[list[int], list[int], list[int], list[int], int, bool]]]:
    max_local_first = int(thresh["max_local_plan_first_allocs"])
    max_local_steady = int(thresh["max_local_plan_steady_allocs"])
    max_dist_warmup = int(thresh["max_distributed_first_call_warmup_allocs"])
    max_dist_shape_scale = int(thresh["max_distributed_shape_scaling_allocs"])

    failures: list[str] = []
    parsed: dict[str, tuple[list[int], list[int], list[int], list[int], int, bool]] = {}
    dist_shape_groups: dict[
        tuple[str, ...], list[tuple[str, list[int], list[int], list[int], list[int]]]
    ] = {}

    for cell_key, metrics in sorted(gates_cells.items()):
        parts = cell_key.split("/")
        family = parts[1]
        ranks = int(parts[9])
        is_local = parts[0].startswith("local-")
        try:
            f_first = parse_rank_vec(cell_key, "fwd_first_by_rank", metrics.get("fwd_first_by_rank"), ranks)
            f_steady = parse_rank_vec(cell_key, "fwd_steady_by_rank", metrics.get("fwd_steady_by_rank"), ranks)
            pfi_first = parse_rank_vec(
                cell_key, "post_fwd_inv_first_by_rank", metrics.get("post_fwd_inv_first_by_rank"), ranks
            )
            i_steady = parse_rank_vec(cell_key, "inv_steady_by_rank", metrics.get("inv_steady_by_rank"), ranks)
            t_fwd = parse_rank_vec(cell_key, "transport_fwd_by_rank", metrics.get("transport_fwd_by_rank"), ranks)
            t_inv = parse_rank_vec(cell_key, "transport_inv_by_rank", metrics.get("transport_inv_by_rank"), ranks)
            peak_b = parse_nonneg_int(
                cell_key, "max_rank_peak_live_bytes", metrics.get("max_rank_peak_live_bytes")
            )
            inv_indep_raw = metrics.get("inv_first_independent")
            if not isinstance(inv_indep_raw, bool):
                raise ValueError(f"{cell_key}: inv_first_independent={inv_indep_raw!r} must be boolean")
            inv_indep = inv_indep_raw
            i_first_raw = metrics.get("inv_first_by_rank")
            i_first = (
                parse_rank_vec(cell_key, "inv_first_by_rank", i_first_raw, ranks)
                if inv_indep
                else None
            )
        except ValueError as exc:
            failures.append(f"{label} {exc}")
            continue

        if not inv_indep:
            if i_first_raw is not None:
                failures.append(
                    f"{label} {cell_key}: non-independent inverse-first cell must emit null inv_first_by_rank"
                )
                continue
            if is_local or "_inplace_" not in family:
                failures.append(
                    f"{label} {cell_key}: family {family!r} requires independent inverse-first measurement (inv_first_independent=true)"
                )
                continue

        for r in range(ranks):
            if f_steady[r] < t_fwd[r] or i_steady[r] < t_inv[r]:
                failures.append(
                    f"{label} invalid transport allocation split {cell_key} rank {r}: "
                    f"steady=({f_steady[r]},{i_steady[r]}) < transport=({t_fwd[r]},{t_inv[r]})"
                )

        nt_fwd = [f_steady[r] - t_fwd[r] for r in range(ranks)]
        nt_inv = [i_steady[r] - t_inv[r] for r in range(ranks)]
        parsed[cell_key] = (f_steady, i_steady, nt_fwd, nt_inv, peak_b, inv_indep)

        if is_local:
            if not inv_indep or i_first is None:
                failures.append(f"{label} local cell must measure independent inverse-first: {cell_key}")
            elif (
                any(v > max_local_first for v in f_first)
                or any(v > max_local_first for v in i_first)
                or any(v > max_local_first for v in pfi_first)
            ):
                failures.append(
                    f"{label} local first-call allocation regression {cell_key}: "
                    f"fwd_first={f_first}, inv_first={i_first}, post_fwd_inv={pfi_first}"
                )
            if any(v > max_local_steady for v in f_steady) or any(v > max_local_steady for v in i_steady):
                failures.append(
                    f"{label} local steady-state allocation regression {cell_key}: "
                    f"fwd_steady={f_steady}, inv_steady={i_steady}"
                )
        else:
            for r in range(ranks):
                if abs(f_first[r] - f_steady[r]) > max_dist_warmup:
                    failures.append(
                        f"{label} distributed forward-first warmup allocation regression {cell_key} rank {r}: "
                        f"first={f_first[r]} vs steady={f_steady[r]}"
                    )
                if abs(pfi_first[r] - i_steady[r]) > max_dist_warmup:
                    failures.append(
                        f"{label} distributed post-forward inverse warmup regression {cell_key} rank {r}: "
                        f"first={pfi_first[r]} vs steady={i_steady[r]}"
                    )
                if inv_indep and i_first is not None and abs(i_first[r] - i_steady[r]) > max_dist_warmup:
                    failures.append(
                        f"{label} distributed inverse-first warmup allocation regression {cell_key} rank {r}: "
                        f"first={i_first[r]} vs steady={i_steady[r]}"
                    )
            group_key = (parts[0], parts[1], parts[2], parts[3], parts[7], parts[8], parts[9])
            shape_tag = f"{parts[4]}x{parts[5]}x{parts[6]}"
            dist_shape_groups.setdefault(group_key, []).append(
                (shape_tag, f_steady, i_steady, nt_fwd, nt_inv)
            )

    for group_key, entries in sorted(dist_shape_groups.items()):
        if len(entries) > 1:
            ranks = int(group_key[6])
            for r in range(ranks):
                fwds_r = [e[1][r] for e in entries]
                invs_r = [e[2][r] for e in entries]
                ntf_r = [e[3][r] for e in entries]
                nti_r = [e[4][r] for e in entries]
                if (
                    (max(fwds_r) - min(fwds_r)) > max_dist_shape_scale
                    or (max(invs_r) - min(invs_r)) > max_dist_shape_scale
                    or (max(ntf_r) - min(ntf_r)) > max_dist_shape_scale
                    or (max(nti_r) - min(nti_r)) > max_dist_shape_scale
                ):
                    failures.append(
                        f"{label} distributed shape-scaling allocation regression {group_key} rank {r}: "
                        f"total_fwd={fwds_r}, total_inv={invs_r}, non_transport_fwd={ntf_r}, non_transport_inv={nti_r}"
                    )

    return failures, parsed


def evaluate(
    gates_yaml: pathlib.Path,
    baseline_dir: pathlib.Path,
    candidate_dir: pathlib.Path,
    baseline_gates_path: pathlib.Path,
    candidate_gates_path: pathlib.Path,
    allow_newly_skipped: list[str] | None = None,
    repo_root: pathlib.Path | None = None,
) -> tuple[int, list[str]]:
    gates_yaml = gates_yaml.resolve()
    root = (repo_root or gates_yaml.parent.parent).resolve()
    cfg = yaml.safe_load(gates_yaml.read_text(encoding="utf-8"))
    expected_t0_sha = str(cfg["baseline_commit"])
    noise_cfg = cfg["noise_disqualification"]
    thresh = cfg["thresholds"]

    try:
        base_manifest, base_sets, base_status = load_run_dir("baseline", baseline_dir, root)
        cand_manifest, cand_sets, cand_status = load_run_dir("candidate", candidate_dir, root)
        base_gmeta, base_gates = load_and_verify_gates_file(
            "baseline", baseline_dir, baseline_gates_path, base_manifest, base_status
        )
        cand_gmeta, cand_gates = load_and_verify_gates_file(
            "candidate", candidate_dir, candidate_gates_path, cand_manifest, cand_status
        )
    except Exception as exc:  # noqa: BLE001
        return 1, [f"validation error: {exc}", "VERDICT: FAIL"]

    comp_errs = check_comparability(
        base_manifest, cand_manifest, base_gmeta, cand_gmeta, expected_t0_sha
    )
    if comp_errs:
        return 1, [*comp_errs, "VERDICT: FAIL"]

    try:
        noisy = check_noise("baseline", base_manifest, base_sets, noise_cfg)
        noisy.extend(check_noise("candidate", cand_manifest, cand_sets, noise_cfg))
    except Exception as exc:  # noqa: BLE001
        return 1, [f"noise gate configuration/sample error: {exc}", "VERDICT: FAIL"]
    if noisy:
        return 2, [*noisy, f"disqualified {len(noisy)} noisy cell check(s)", "VERDICT: INCONCLUSIVE"]

    failures: list[str] = []
    waiver_patterns = [re.compile(pat) for pat in (allow_newly_skipped or [])]

    for key in sorted(set(base_status) & set(cand_status)):
        if base_status[key] == "ok" and cand_status[key] != "ok":
            key_text = canonical_key(key)
            if not any(p.search(key_text) for p in waiver_patterns):
                failures.append(f"newly skipped cell without waiver: {key_text}")

    allow_dist_increase = bool(thresh["allow_distributed_steady_alloc_increase"])
    max_mem_ratio = float(thresh["max_peak_rust_live_bytes_ratio"])

    base_alloc_errs, base_parsed = check_intrinsic_allocations("baseline", base_gates, thresh)
    failures.extend(base_alloc_errs)
    if candidate_dir.resolve() == baseline_dir.resolve() and candidate_gates_path.resolve() == baseline_gates_path.resolve():
        cand_parsed = base_parsed
    else:
        cand_alloc_errs, cand_parsed = check_intrinsic_allocations("candidate", cand_gates, thresh)
        failures.extend(cand_alloc_errs)

    for cell_key in sorted(set(base_parsed) & set(cand_parsed)):
        parts = cell_key.split("/")
        ranks = int(parts[9])
        is_local = parts[0].startswith("local-")
        bf, bi, b_nt_f, b_nt_i, b_bytes, b_inv_indep = base_parsed[cell_key]
        cf, ci, c_nt_f, c_nt_i, c_bytes, c_inv_indep = cand_parsed[cell_key]

        if b_inv_indep and not c_inv_indep:
            failures.append(
                f"independent inverse-first measurement dropped in candidate: {cell_key}"
            )

        if not is_local and not allow_dist_increase:
            for r in range(ranks):
                if c_nt_f[r] > b_nt_f[r] or c_nt_i[r] > b_nt_i[r]:
                    failures.append(
                        f"distributed non-transport (local-stage/preflight) allocation increase "
                        f"{cell_key} rank {r}: fwd={c_nt_f[r]} (T0 {b_nt_f[r]}), inv={c_nt_i[r]} (T0 {b_nt_i[r]})"
                    )
                if cf[r] > bf[r] or ci[r] > bi[r]:
                    failures.append(
                        f"distributed total steady allocation increase {cell_key} rank {r}: "
                        f"fwd={cf[r]} (T0 {bf[r]}), inv={ci[r]} (T0 {bi[r]})"
                    )

        if b_bytes > 0 and c_bytes > max_mem_ratio * b_bytes:
            ratio = c_bytes / b_bytes
            failures.append(
                f"peak live-byte regression {cell_key}: {c_bytes} B vs T0 {b_bytes} B "
                f"({ratio:.4f}x > {max_mem_ratio:.2f}x)"
            )

    max_rt_ratio = float(thresh["max_median_runtime_ratio"])
    tiny_regimes = set(thresh.get("tiny_edge_regimes") or [])
    tiny_slack_ms = float(thresh["tiny_cell_abs_slack_ms"])

    for key in sorted(set(base_sets) & set(cand_sets)):
        base_pooled = [v for s in base_sets[key] for v in s]
        cand_pooled = [v for s in cand_sets[key] for v in s]
        base_med = statistics.median(base_pooled)
        cand_med = statistics.median(cand_pooled)
        if key[0] in tiny_regimes:
            limit_ms = max(max_rt_ratio * base_med, base_med + tiny_slack_ms)
        else:
            limit_ms = max_rt_ratio * base_med
        if cand_med > limit_ms:
            ratio = cand_med / base_med
            failures.append(
                f"runtime regression {canonical_key(key)}: candidate={cand_med:.6f} ms > "
                f"limit={limit_ms:.6f} ms (T0={base_med:.6f} ms, {ratio:.4f}x)"
            )

    if failures:
        return 1, [*failures, f"failed {len(failures)} gate check(s)", "VERDICT: FAIL"]

    return 0, [
        f"checked {len(cand_sets)} timed cell(s) and {len(cand_gates)} gate cell(s) against T0 {expected_t0_sha[:12]}",
        "VERDICT: PASS",
    ]


def find_t0_baseline_run(repo_root: pathlib.Path, profile: str, suite_id: str, t0_sha: str) -> pathlib.Path | None:
    suite_dir = repo_root / "data" / "results" / profile / suite_id
    if not suite_dir.is_dir():
        return None
    matches: list[tuple[str, pathlib.Path]] = []
    for mpath in sorted(suite_dir.glob("*/run.yaml")):
        data = yaml.safe_load(mpath.read_text(encoding="utf-8"))
        if (data.get("library") or {}).get("commit") == t0_sha and (data.get("library") or {}).get("dirty") is False:
            matches.append((str(data.get("timestamp") or mpath.parent.name), mpath.parent))
    if not matches:
        return None
    matches.sort(key=lambda pair: pair[0])
    return matches[-1][1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gates",
        default="benchmarks/t0-gates.yaml",
        help="Path to benchmarks/t0-gates.yaml",
    )
    parser.add_argument("--baseline-run", required=True, help="Path to T0 baseline run directory")
    parser.add_argument(
        "--candidate-run",
        help="Path to candidate run directory (defaults to --baseline-run to self-check T0 before publication)",
    )
    parser.add_argument(
        "--baseline-gates",
        help="Path to T0 gates.json (defaults to <baseline-run>/gates.json)",
    )
    parser.add_argument(
        "--candidate-gates",
        help="Path to candidate gates.json (defaults to <candidate-run>/gates.json)",
    )
    parser.add_argument(
        "--allow-newly-skipped",
        action="append",
        default=[],
        help="Regex pattern for explicitly waived newly-skipped cells (may be repeated)",
    )
    args = parser.parse_args()

    base_dir = pathlib.Path(args.baseline_run)
    cand_dir = pathlib.Path(args.candidate_run) if args.candidate_run else base_dir
    base_gates = pathlib.Path(args.baseline_gates) if args.baseline_gates else (base_dir / "gates.json")
    cand_gates = pathlib.Path(args.candidate_gates) if args.candidate_gates else (cand_dir / "gates.json")

    waivers = list(args.allow_newly_skipped)
    waiver_file = cand_dir / "gate_waivers.yaml"
    if waiver_file.is_file():
        wdata = yaml.safe_load(waiver_file.read_text(encoding="utf-8")) or {}
        waivers.extend(str(x) for x in (wdata.get("allow_newly_skipped") or []))

    code, lines = evaluate(
        pathlib.Path(args.gates),
        base_dir,
        cand_dir,
        base_gates,
        cand_gates,
        allow_newly_skipped=waivers,
    )
    stream = sys.stdout if code == 0 else sys.stderr
    for line in lines:
        print(line, file=stream)
    return code


if __name__ == "__main__":
    sys.exit(main())
