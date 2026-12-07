"""Contract tests for `scripts/check_t0_gates.py` and `scripts/publish_report.py` (`#232`)."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import pathlib
import shutil
import tempfile
import unittest

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
GATES_YAML = REPO_ROOT / "benchmarks" / "t0-gates.yaml"
T0_SHA = "26c11b0275b19c76314bd4e845537907de28d997"


def load_script_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CHECKER = load_script_module("check_t0_gates", "scripts/check_t0_gates.py")
PUBLISHER = load_script_module("publish_report_wrapper", "scripts/publish_report.py")

CSV_COLUMNS = [
    "regime",
    "family",
    "dtype",
    "order",
    "m",
    "n",
    "k",
    "batch",
    "row",
    "threads",
    "total_ms",
    "per_item_us",
    "status",
    "note",
    "samples_ms",
    "rayon_threads",
    "vendor_threads",
]


def setup_mini_repo(root: pathlib.Path) -> pathlib.Path:
    (root / "benchmarks" / "suites").mkdir(parents=True, exist_ok=True)
    (root / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(GATES_YAML, root / "benchmarks" / "t0-gates.yaml")
    shutil.copyfile(
        REPO_ROOT / "scripts" / "check_t0_gates.py", root / "scripts" / "check_t0_gates.py"
    )
    (root / "benchmarks" / "campaign.yaml").write_text(
        yaml.safe_dump({"timing": {"prime_ms": 250, "reps": 7, "statistic": "median"}}),
        encoding="utf-8",
    )
    (root / "benchmarks" / "suites" / "mini-local.yaml").write_text(
        yaml.safe_dump(
            {
                "id": "mini-local",
                "family_groups": {
                    "g1d": ["c2c_1d"],
                    "g3d": ["c2c_nd_inplace"],
                },
                "runs": [
                    {
                        "threads": [1],
                        "dtypes": ["f64"],
                        "engines": ["rustfft", "fftw"],
                        "populations": [
                            {"regime": "local-1d", "groups": ["g1d"], "n": [63], "batch": [1]},
                            {
                                "regime": "local-3d",
                                "groups": ["g3d"],
                                "n": ["32x32x32"],
                                "batch": [1],
                            },
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (root / "benchmarks" / "suites" / "mini-dist.yaml").write_text(
        yaml.safe_dump(
            {
                "id": "mini-dist",
                "family_groups": {"gdist": ["dist_c2c_p2p", "dist_c2c_inplace_p2p"]},
                "runs": [
                    {
                        "threads": [4],
                        "dtypes": ["f64"],
                        "engines": ["rustfft", "fftw"],
                        "populations": [
                            {
                                "regime": "dist-3d",
                                "groups": ["gdist"],
                                "n": ["32x32x32", "64x64x64"],
                                "batch": [1],
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return root / "benchmarks" / "t0-gates.yaml"


def write_declared_suite_run(
    repo_root: pathlib.Path,
    run_dir: pathlib.Path,
    suite_id: str,
    *,
    commit: str = T0_SHA,
    library_dirty: bool = False,
    elf_sha: str = "e" * 64,
    lock_content: bytes = b"# synthetic Cargo.lock.resolved\n",
    build_profile: str = "release",
    build_rustc: str = "rustc 1.96.0 (synthetic)",
    toolchain_rustc: str | None = None,
    mpi_library_version: str = "Open MPI v4.1.6 (synthetic)",
    mpi_library_sha256: str = "1" * 64,
    fftw_available: bool = True,
    fftw_f64_version: str = "fftw-3.3.10",
    fftw_f64_sha256: str | None = None,
    fftw_f32_version: str = "fftw-3.3.10-sse2-avx",
    fftw_f32_sha256: str | None = None,
    covers_declared_suite: bool = True,
    omit_first_cell: bool = False,
    omit_second_set: bool = False,
    failed_cells: list[str] | None = None,
    priming_ms: int = 250,
    power: dict[str, str] | None = None,
    guard_text: str = "pinned.sh: cpus 16 idle before and after (attempt 1)\n",
    rustfft_samples_run0: list[float] | None = None,
    rustfft_samples_run1: list[float] | None = None,
    fftw_status: str = "ok",
    peak_bytes: int = 500_000,
    gate_cell_overrides: dict[str, dict] | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    suite_cfg = yaml.safe_load(
        (repo_root / "benchmarks" / "suites" / f"{suite_id}.yaml").read_text(encoding="utf-8")
    )
    fgroups = suite_cfg.get("family_groups") or {}
    spec_pops: list[dict] = []
    spec_dtypes: list[str] = []
    spec_engines: list[str] = []
    for rb in suite_cfg.get("runs") or []:
        spec_dtypes = [str(x) for x in rb["dtypes"]]
        spec_engines = [str(x) for x in rb["engines"]]
        for pop in rb["populations"]:
            fams: list[str] = []
            for g in pop["groups"]:
                for f in fgroups.get(g, []):
                    if f not in fams:
                        fams.append(f)
            spec_pops.append(
                {
                    "regime": str(pop["regime"]),
                    "families": fams,
                    "n": [str(x) for x in pop["n"]],
                    "batch": [int(x) for x in pop["batch"]],
                }
            )
    if omit_first_cell:
        spec_pops = spec_pops[1:]

    cells: list[tuple[str, ...]] = []
    all_threads = sorted({str(t) for rb in (suite_cfg.get("runs") or []) for t in rb["threads"]})
    for pop in spec_pops:
        for fam in pop["families"]:
            for dt in spec_dtypes:
                for sh in pop["n"]:
                    m, n, k = CHECKER.shape_mnk(sh, fam)
                    for b in pop["batch"]:
                        for eng in spec_engines:
                            for thr in all_threads:
                                cells.append(
                                    (pop["regime"], fam, dt, "", m, n, k, str(b), eng, thr)
                                )
    cells.sort()

    s0 = rustfft_samples_run0 or [1.00, 1.01, 0.99, 1.00, 1.01, 1.00, 0.99]
    s1 = rustfft_samples_run1 or [1.00, 1.00, 1.01, 0.99, 1.00, 1.01, 1.00]
    fftw_s = [0.80, 0.80, 0.81, 0.79, 0.80, 0.80, 0.81]

    lock_sha = hashlib.sha256(lock_content).hexdigest()
    launcher_body = (
        "#!/usr/bin/env bash\n"
        f"# commit={commit}\n"
        f'EXPECTED_ELF_SHA="{elf_sha}"\n'
        f'EXPECTED_LOCK_SHA="{lock_sha}"\n'
    ).encode("utf-8")
    binary_sha = hashlib.sha256(launcher_body).hexdigest()
    eff_f64_sha = (
        fftw_f64_sha256
        if fftw_f64_sha256 is not None
        else ("unavailable" if fftw_f64_version == "unavailable" else "2" * 64)
    )
    eff_f32_sha = (
        fftw_f32_sha256
        if fftw_f32_sha256 is not None
        else ("unavailable" if fftw_f32_version == "unavailable" else "3" * 64)
    )
    eff_tc_rustc = (
        toolchain_rustc
        if toolchain_rustc is not None
        else f"{build_rustc}\nbinary: rustc\nhost: x86_64-unknown-linux-gnu\n"
    )
    (run_dir / "pbench-launch").write_bytes(launcher_body)
    (run_dir / "Cargo.lock.resolved").write_bytes(lock_content)
    (run_dir / "binary-info.txt").write_text(
        "\n".join(
            [
                "vendor.name=none",
                "vendor.linkage=none",
                f"fftw.available={'true' if fftw_available else 'false'}",
                f"fftw.f64_version={fftw_f64_version}",
                f"fftw.f64_sha256={eff_f64_sha}",
                f"fftw.f32_version={fftw_f32_version}",
                f"fftw.f32_sha256={eff_f32_sha}",
                f"mpi.library_version={mpi_library_version}",
                f"mpi.library_sha256={mpi_library_sha256}",
                f"pencil.commit={commit}",
                f"pencil.dirty={'true' if library_dirty else 'false'}",
                f"build.profile={build_profile}",
                f"build.rustc={build_rustc}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    by_reg_thr: dict[tuple[str, str], list[tuple[str, ...]]] = {}
    for c in cells:
        by_reg_thr.setdefault((c[0], c[9]), []).append(c)

    verify_files: list[str] = []
    result_files: list[str] = []
    affinity_files: list[str] = []
    guard_logs: list[str] = []
    thread_counts = sorted({int(c[9]) for c in cells})
    cpu_sets = {str(t): ("16" if t == 1 else f"16-{15 + t}") for t in thread_counts}

    def write_group_csv(
        fname: str,
        group_cells: list[tuple[str, ...]],
        row_order: list[str],
        samples_for_row: dict[str, list[float]],
        verified_only: bool,
    ) -> None:
        ordered = sorted(
            group_cells,
            key=lambda c: (row_order.index(c[8]) if c[8] in row_order else 99, c),
        )
        with (run_dir / fname).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for c in ordered:
                regime, fam, dt, order, m, n, k, batch, rname, thr = c
                st = fftw_status if rname == "fftw" else "ok"
                if verified_only or st == "skipped":
                    writer.writerow(
                        {
                            "regime": regime,
                            "family": fam,
                            "dtype": dt,
                            "order": order,
                            "m": m,
                            "n": n,
                            "k": k,
                            "batch": batch,
                            "row": rname,
                            "threads": thr,
                            "total_ms": "0.000000" if (verified_only and st == "ok") else "",
                            "per_item_us": "0.000000" if (verified_only and st == "ok") else "",
                            "status": st,
                            "note": "waived" if st == "skipped" else "",
                            "samples_ms": "",
                            "rayon_threads": thr,
                            "vendor_threads": thr,
                        }
                    )
                else:
                    vals = samples_for_row[rname]
                    med = sorted(vals)[len(vals) // 2]
                    writer.writerow(
                        {
                            "regime": regime,
                            "family": fam,
                            "dtype": dt,
                            "order": order,
                            "m": m,
                            "n": n,
                            "k": k,
                            "batch": batch,
                            "row": rname,
                            "threads": thr,
                            "total_ms": f"{med:.9f}",
                            "per_item_us": f"{med * 1000.0 / int(batch):.9f}",
                            "status": "ok",
                            "note": "",
                            "samples_ms": json.dumps([round(v, 9) for v in vals]),
                            "rayon_threads": thr,
                            "vendor_threads": thr,
                        }
                    )
        thr_key = group_cells[0][9]
        aff_name = f"{fname}.affinity"
        (run_dir / aff_name).write_text(f"cpus_allowed_list={cpu_sets[thr_key]}\n", encoding="utf-8")
        affinity_files.append(aff_name)
        g_name = f"{pathlib.Path(fname).stem}.guard"
        (run_dir / g_name).write_text(guard_text, encoding="utf-8")
        guard_logs.append(g_name)

    for (regime, thr), group_cells in sorted(by_reg_thr.items()):
        vname = f"verify-{regime}-{thr}t.csv"
        write_group_csv(vname, group_cells, ["rustfft", "fftw"], {}, verified_only=True)
        verify_files.append(vname)

        r0 = f"run0-{regime}-{thr}t.csv"
        write_group_csv(
            r0,
            group_cells,
            ["rustfft", "fftw"],
            {"rustfft": s0, "fftw": fftw_s},
            verified_only=False,
        )
        result_files.append(r0)

        if not omit_second_set:
            r1 = f"run1-{regime}-{thr}t.csv"
            write_group_csv(
                r1,
                group_cells,
                ["fftw", "rustfft"],
                {"rustfft": s1, "fftw": fftw_s},
                verified_only=False,
            )
            result_files.append(r1)

    manifest = {
        "schema_version": 2,
        "campaign_id": "pencil-rs",
        "suite_id": suite_id,
        "target_profile": "xeon6226r-cpu",
        "timestamp": "2026-12-07T00:00:00Z",
        "library": {"name": "pencil-rs", "commit": commit, "dirty": library_dirty},
        "harness": {"commit": "1" * 40, "dirty": False},
        "toolkit": {
            "version": "0.1.0",
            "commit": "6f2135c9f706b75732a67ed9801458604cf7f6b3",
            "dirty": False,
        },
        "binary": {"name": "pbench-launch", "path": str(run_dir / "pbench-launch"), "sha256": binary_sha},
        "build": {
            "toolchain": {"rustc": eff_tc_rustc, "cargo": "cargo 1.96.0"},
            "environment": {},
        },
        "host": {
            "hostname": "xeon6226r-test",
            "cpu": "Intel(R) Xeon(R) Gold 6226R CPU @ 2.90GHz",
            "arch": "x86_64",
            "kernel": "6.8.0",
            "logical_cpus": 64,
            "l3": "22M",
            "numa": {"node0": "0-15,32-47", "node1": "16-31,48-63"},
            "power": {"intel_pstate_no_turbo": "1"} if power is None else power,
        },
        "threads": {
            "counts": thread_counts,
            "pinned": True,
            "cpu_sets": cpu_sets,
            "allocation": {"ok": True, "checked_files": len(affinity_files)},
        },
        "guards": {
            "idle_window_seconds": 3,
            "max_busy_percent": 5.0,
            "sibling_aware": True,
            "logs": guard_logs,
        },
        "timing_policy": {
            "statistic": "median",
            "repetitions": 7,
            "minimum_untimed_priming_ms": priming_ms,
            "row_rotation_step": 1,
        },
        "run_spec": {
            "aa": 2,
            "dtypes": spec_dtypes,
            "engines": spec_engines,
            "populations": spec_pops,
            "covers_declared_suite": covers_declared_suite,
        },
        "verification_files": verify_files,
        "result_files": result_files,
        "affinity_files": affinity_files,
        "failed_cells": list(failed_cells or []),
    }
    (run_dir / "run.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")

    gates_cells: dict[str, dict] = {}
    overrides = gate_cell_overrides or {}
    for c in cells:
        st = fftw_status if c[8] == "fftw" else "ok"
        if st != "ok":
            continue
        ckey = CHECKER.canonical_key(c)
        ranks = int(c[9])
        is_local = c[0].startswith("local-")
        if is_local:
            default_cell = {
                "plan_ms": 0.05,
                "first_exec_ms": 0.10,
                "fwd_first_by_rank": [0] * ranks,
                "fwd_steady_by_rank": [0] * ranks,
                "post_fwd_inv_first_by_rank": [0] * ranks,
                "inv_first_independent": True,
                "inv_first_by_rank": [0] * ranks,
                "inv_steady_by_rank": [0] * ranks,
                "transport_fwd_by_rank": [0] * ranks,
                "transport_inv_by_rank": [0] * ranks,
                "max_rank_peak_live_bytes": peak_bytes,
            }
        else:
            is_stateful_inplace = "_inplace_" in c[1]
            default_cell = {
                "plan_ms": 0.25,
                "first_exec_ms": 0.40,
                "fwd_first_by_rank": [16] * ranks,
                "fwd_steady_by_rank": [16] * ranks,
                "post_fwd_inv_first_by_rank": [16] * ranks,
                "inv_first_independent": not is_stateful_inplace,
                "inv_first_by_rank": None if is_stateful_inplace else [16] * ranks,
                "inv_steady_by_rank": [16] * ranks,
                "transport_fwd_by_rank": [14] * ranks,
                "transport_inv_by_rank": [14] * ranks,
                "max_rank_peak_live_bytes": peak_bytes,
            }
        if ckey in overrides:
            default_cell.update(overrides[ckey])
        gates_cells[ckey] = default_cell

    gates_payload = {
        "schema_version": 1,
        "suite_id": suite_id,
        "library_commit": commit,
        "library_dirty": library_dirty,
        "build_profile": build_profile,
        "build_rustc": build_rustc,
        "mpi_library_version": mpi_library_version,
        "mpi_library_sha256": mpi_library_sha256,
        "fftw_available": fftw_available,
        "fftw_f64_version": fftw_f64_version,
        "fftw_f64_sha256": eff_f64_sha,
        "fftw_f32_version": fftw_f32_version,
        "fftw_f32_sha256": eff_f32_sha,
        "binary_sha256": binary_sha,
        "pbench_elf_sha256": elf_sha,
        "resolved_lock_sha256": lock_sha,
        "cells": gates_cells,
    }
    (run_dir / "gates.json").write_text(
        json.dumps(gates_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


class CheckT0GatesContractTests(unittest.TestCase):
    def test_real_declared_suite_cell_counts_and_full_local_grid(self) -> None:
        local_cells = CHECKER.declared_suite_cells(REPO_ROOT, "pencil-local")
        dist_cells = CHECKER.declared_suite_cells(REPO_ROOT, "pencil-distributed")
        self.assertEqual(len(local_cells), 184)
        self.assertEqual(len(dist_cells), 624)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            full_run = root / "full-local"
            partial_run = root / "partial-local"
            write_declared_suite_run(REPO_ROOT, full_run, "pencil-local")
            code_ok, lines_ok = CHECKER.evaluate(
                GATES_YAML,
                full_run,
                full_run,
                full_run / "gates.json",
                full_run / "gates.json",
                repo_root=REPO_ROOT,
            )
            self.assertEqual(code_ok, 0, lines_ok)

            write_declared_suite_run(
                REPO_ROOT, partial_run, "pencil-local", omit_first_cell=True
            )
            code_partial, lines_partial = CHECKER.evaluate(
                GATES_YAML,
                partial_run,
                partial_run,
                partial_run / "gates.json",
                partial_run / "gates.json",
                repo_root=REPO_ROOT,
            )
            self.assertEqual(code_partial, 1, lines_partial)
            self.assertTrue(
                any(
                    "cover full declared suite" in line or "cover declared suite" in line
                    for line in lines_partial
                ),
                lines_partial,
            )

    def test_clean_candidate_and_self_check_pass_with_exit_0(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp)
            gates_yaml = setup_mini_repo(repo)
            base = repo / "base"
            cand = repo / "cand"
            write_declared_suite_run(repo, base, "mini-local")
            write_declared_suite_run(repo, cand, "mini-local", commit="b" * 40, elf_sha="c" * 64)

            self_code, self_lines = CHECKER.evaluate(
                gates_yaml, base, base, base / "gates.json", base / "gates.json", repo_root=repo
            )
            self.assertEqual(self_code, 0, self_lines)

            code, lines = CHECKER.evaluate(
                gates_yaml, base, cand, base / "gates.json", cand / "gates.json", repo_root=repo
            )
            self.assertEqual(code, 0, lines)
            self.assertEqual(lines[-1], "VERDICT: PASS")

    def test_noisy_run_disqualified_with_exit_2_without_cherry_picking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp)
            gates_yaml = setup_mini_repo(repo)
            base, cand = repo / "base", repo / "cand"
            write_declared_suite_run(repo, base, "mini-local")
            write_declared_suite_run(
                repo,
                cand,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                rustfft_samples_run0=[0.80, 0.85, 1.00, 1.00, 1.15, 1.25, 1.35],
            )
            code, lines = CHECKER.evaluate(
                gates_yaml, base, cand, base / "gates.json", cand / "gates.json", repo_root=repo
            )
            self.assertEqual(code, 2, lines)
            self.assertEqual(lines[-1], "VERDICT: INCONCLUSIVE")

    def test_failed_cells_partial_flag_or_missing_set_fails_with_exit_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp)
            gates_yaml = setup_mini_repo(repo)
            base = repo / "base"
            write_declared_suite_run(repo, base, "mini-local")

            c_failed = repo / "c_failed"
            write_declared_suite_run(
                repo,
                c_failed,
                "mini-local",
                commit="b" * 40,
                omit_second_set=True,
                failed_cells=[{"repeat": 1, "regime": "local-1d", "threads": 1}, {"repeat": 1, "regime": "local-3d", "threads": 1}],
            )
            rc1, l1 = CHECKER.evaluate(
                gates_yaml, base, c_failed, base / "gates.json", c_failed / "gates.json", repo_root=repo
            )
            self.assertEqual(rc1, 1, l1)
            self.assertTrue(any("failed_cells" in line for line in l1), l1)

            c_partial = repo / "c_partial"
            write_declared_suite_run(
                repo,
                c_partial,
                "mini-local",
                commit="b" * 40,
                covers_declared_suite=False,
            )
            rc2, l2 = CHECKER.evaluate(
                gates_yaml, base, c_partial, base / "gates.json", c_partial / "gates.json", repo_root=repo
            )
            self.assertEqual(rc2, 1, l2)

            c_oneset = repo / "c_oneset"
            write_declared_suite_run(
                repo,
                c_oneset,
                "mini-local",
                commit="b" * 40,
                omit_second_set=True,
            )
            rc3, l3 = CHECKER.evaluate(
                gates_yaml, base, c_oneset, base / "gates.json", c_oneset / "gates.json", repo_root=repo
            )
            self.assertEqual(rc3, 1, l3)

    def test_priming_guard_witness_and_turbo_power_gates_fail_self_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp)
            gates_yaml = setup_mini_repo(repo)

            bad_prime = repo / "bad_prime"
            write_declared_suite_run(repo, bad_prime, "mini-local", priming_ms=1)
            rc_p, lp = CHECKER.evaluate(
                gates_yaml,
                bad_prime,
                bad_prime,
                bad_prime / "gates.json",
                bad_prime / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_p, 1, lp)
            self.assertTrue(any("minimum_untimed_priming_ms" in line for line in lp), lp)

            bad_guard = repo / "bad_guard"
            write_declared_suite_run(
                repo, bad_guard, "mini-local", guard_text="unverified run without idle check\n"
            )
            rc_g, lg = CHECKER.evaluate(
                gates_yaml,
                bad_guard,
                bad_guard,
                bad_guard / "gates.json",
                bad_guard / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_g, 1, lg)
            self.assertTrue(any("idle before and after" in line for line in lg), lg)

            bad_turbo = repo / "bad_turbo"
            write_declared_suite_run(
                repo, bad_turbo, "mini-local", power={"intel_pstate_no_turbo": "0"}
            )
            rc_t, lt = CHECKER.evaluate(
                gates_yaml,
                bad_turbo,
                bad_turbo,
                bad_turbo / "gates.json",
                bad_turbo / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_t, 1, lt)

            empty_power = repo / "empty_power"
            write_declared_suite_run(repo, empty_power, "mini-local", power={})
            rc_e, le = CHECKER.evaluate(
                gates_yaml,
                empty_power,
                empty_power,
                empty_power / "gates.json",
                empty_power / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_e, 1, le)

            dup_guard = repo / "dup_guard"
            write_declared_suite_run(repo, dup_guard, "mini-local")
            m_dup = yaml.safe_load((dup_guard / "run.yaml").read_text(encoding="utf-8"))
            first_guard = m_dup["guards"]["logs"][0]
            m_dup["guards"]["logs"] = [first_guard] * len(m_dup["guards"]["logs"])
            (dup_guard / "run.yaml").write_text(
                yaml.safe_dump(m_dup, sort_keys=False), encoding="utf-8"
            )
            rc_dg, l_dg = CHECKER.evaluate(
                gates_yaml,
                dup_guard,
                dup_guard,
                dup_guard / "gates.json",
                dup_guard / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_dg, 1, l_dg)
            self.assertTrue(any("1-to-1 <stem>.guard" in line for line in l_dg), l_dg)

            narrow_verify = repo / "narrow_verify"
            write_declared_suite_run(repo, narrow_verify, "mini-dist")
            m_nv = yaml.safe_load((narrow_verify / "run.yaml").read_text(encoding="utf-8"))
            m_nv["verification"] = {"grid": {"n": ["32x32x32"]}}
            (narrow_verify / "run.yaml").write_text(
                yaml.safe_dump(m_nv, sort_keys=False), encoding="utf-8"
            )
            rc_nv, l_nv = CHECKER.evaluate(
                gates_yaml,
                narrow_verify,
                narrow_verify,
                narrow_verify / "gates.json",
                narrow_verify / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_nv, 1, l_nv)
            self.assertTrue(any("verification.grid" in line for line in l_nv), l_nv)

            reused_run_as_verify = repo / "reused_run_as_verify"
            write_declared_suite_run(repo, reused_run_as_verify, "mini-dist")
            m_rv = yaml.safe_load((reused_run_as_verify / "run.yaml").read_text(encoding="utf-8"))
            m_rv["verification_files"] = ["run0-dist-3d-4t.csv"]
            m_rv["guards"]["logs"] = sorted(
                {f"{pathlib.Path(x).stem}.guard" for x in m_rv["verification_files"] + m_rv["result_files"]}
            )
            (reused_run_as_verify / "run.yaml").write_text(
                yaml.safe_dump(m_rv, sort_keys=False), encoding="utf-8"
            )
            rc_rv, l_rv = CHECKER.evaluate(
                gates_yaml,
                reused_run_as_verify,
                reused_run_as_verify,
                reused_run_as_verify / "gates.json",
                reused_run_as_verify / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_rv, 1, l_rv)
            self.assertTrue(
                any("verification_files must be distinct verify-*.csv" in line for line in l_rv),
                l_rv,
            )

    def test_provenance_tampering_archived_launcher_or_lockfile_fails_with_exit_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp)
            gates_yaml = setup_mini_repo(repo)
            base, cand = repo / "base", repo / "cand"
            write_declared_suite_run(repo, base, "mini-local")
            write_declared_suite_run(repo, cand, "mini-local", commit="b" * 40, elf_sha="c" * 64)

            rc_reuse, l_reuse = CHECKER.evaluate(
                gates_yaml, base, cand, base / "gates.json", base / "gates.json", repo_root=repo
            )
            self.assertEqual(rc_reuse, 1, l_reuse)

            tampered_elf = repo / "tampered_elf"
            write_declared_suite_run(
                repo, tampered_elf, "mini-local", commit="b" * 40, elf_sha="c" * 64
            )
            gdata = json.loads((tampered_elf / "gates.json").read_text(encoding="utf-8"))
            gdata["pbench_elf_sha256"] = "d" * 64
            (tampered_elf / "gates.json").write_text(json.dumps(gdata), encoding="utf-8")
            rc_elf, l_elf = CHECKER.evaluate(
                gates_yaml,
                base,
                tampered_elf,
                base / "gates.json",
                tampered_elf / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_elf, 1, l_elf)
            self.assertTrue(any("EXPECTED_ELF_SHA" in line for line in l_elf), l_elf)

            tampered_lock = repo / "tampered_lock"
            write_declared_suite_run(
                repo, tampered_lock, "mini-local", commit="b" * 40, elf_sha="c" * 64
            )
            (tampered_lock / "Cargo.lock.resolved").write_bytes(b"tampered lock\n")
            rc_lock, l_lock = CHECKER.evaluate(
                gates_yaml,
                base,
                tampered_lock,
                base / "gates.json",
                tampered_lock / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_lock, 1, l_lock)
            self.assertTrue(any("Cargo.lock.resolved" in line for line in l_lock), l_lock)

            same_ver_diff_so = repo / "same_ver_diff_so"
            write_declared_suite_run(
                repo,
                same_ver_diff_so,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                fftw_f64_version="fftw-3.3.10",
                fftw_f64_sha256="9" * 64,
            )
            rc_so, l_so = CHECKER.evaluate(
                gates_yaml,
                base,
                same_ver_diff_so,
                base / "gates.json",
                same_ver_diff_so / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_so, 1, l_so)
            self.assertTrue(any("gates.fftw_f64_sha256 mismatch" in line for line in l_so), l_so)

            swapped_ld_after_run = repo / "swapped_ld_after_run"
            write_declared_suite_run(
                repo,
                swapped_ld_after_run,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
            )
            b_ld = (swapped_ld_after_run / "binary-info.txt").read_text(encoding="utf-8")
            (swapped_ld_after_run / "binary-info.txt").write_text(
                b_ld.replace(f"fftw.f64_sha256={'2' * 64}", f"fftw.f64_sha256={'8' * 64}"),
                encoding="utf-8",
            )
            rc_ld, l_ld = CHECKER.evaluate(
                gates_yaml,
                base,
                swapped_ld_after_run,
                base / "gates.json",
                swapped_ld_after_run / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_ld, 1, l_ld)
            self.assertTrue(any("fftw.f64_sha256" in line for line in l_ld), l_ld)

            bad_tc_rustc = repo / "bad_tc_rustc"
            write_declared_suite_run(
                repo,
                bad_tc_rustc,
                "mini-local",
                toolchain_rustc="rustc 1.97.0 (contradictory)\nbinary: rustc\n",
            )
            rc_tc, l_tc = CHECKER.evaluate(
                gates_yaml,
                bad_tc_rustc,
                bad_tc_rustc,
                bad_tc_rustc / "gates.json",
                bad_tc_rustc / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_tc, 1, l_tc)
            self.assertTrue(any("build.toolchain.rustc first line" in line for line in l_tc), l_tc)

            diff_runtime = repo / "diff_runtime"
            write_declared_suite_run(
                repo,
                diff_runtime,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                mpi_library_version="MPICH 4.2.0",
                fftw_f64_version="fftw-3.3.8",
            )
            rc_rt, l_rt = CHECKER.evaluate(
                gates_yaml,
                base,
                diff_runtime,
                base / "gates.json",
                diff_runtime / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_rt, 1, l_rt)
            self.assertTrue(any("gates.mpi_library_version mismatch" in line for line in l_rt), l_rt)
            self.assertTrue(any("gates.fftw_f64_version mismatch" in line for line in l_rt), l_rt)

            drifted_binfo = repo / "drifted_binfo"
            write_declared_suite_run(
                repo,
                drifted_binfo,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
            )
            btxt = (drifted_binfo / "binary-info.txt").read_text(encoding="utf-8")
            (drifted_binfo / "binary-info.txt").write_text(
                btxt.replace("fftw.f64_version=fftw-3.3.10", "fftw.f64_version=fftw-3.3.9"),
                encoding="utf-8",
            )
            rc_bi, l_bi = CHECKER.evaluate(
                gates_yaml,
                base,
                drifted_binfo,
                base / "gates.json",
                drifted_binfo / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_bi, 1, l_bi)
            self.assertTrue(any("binary-info.txt" in line for line in l_bi), l_bi)

            partial_fftw = repo / "partial_fftw"
            write_declared_suite_run(
                repo,
                partial_fftw,
                "mini-local",
                fftw_available=False,
                fftw_f64_version="fftw-3.3.10",
                fftw_f32_version="unavailable",
                fftw_status="skipped",
            )
            rc_pf, l_pf = CHECKER.evaluate(
                gates_yaml,
                partial_fftw,
                partial_fftw,
                partial_fftw / "gates.json",
                partial_fftw / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_pf, 0, l_pf)

    def test_local_allocation_regressions_fail_with_exit_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp)
            gates_yaml = setup_mini_repo(repo)
            base, cand = repo / "base", repo / "cand"
            write_declared_suite_run(repo, base, "mini-local")
            target_cell = "local-3d/c2c_nd_inplace/f64//32/32/32/1/rustfft/1"
            write_declared_suite_run(
                repo,
                cand,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                gate_cell_overrides={target_cell: {"inv_first_by_rank": [1]}},
            )
            rc, lines = CHECKER.evaluate(
                gates_yaml, base, cand, base / "gates.json", cand / "gates.json", repo_root=repo
            )
            self.assertEqual(rc, 1, lines)
            self.assertTrue(any("local first-call allocation regression" in line for line in lines), lines)

    def test_distributed_non_max_rank_and_transport_masked_increases_fail_with_exit_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp)
            gates_yaml = setup_mini_repo(repo)
            cell32 = "dist-3d/dist_c2c_p2p/f64//32/32/32/1/rustfft/4"
            cell64 = "dist-3d/dist_c2c_p2p/f64//64/64/64/1/rustfft/4"

            base = repo / "base"
            write_declared_suite_run(
                repo,
                base,
                "mini-dist",
                gate_cell_overrides={
                    ckey: {
                        "fwd_first_by_rank": [16, 14, 14, 14],
                        "fwd_steady_by_rank": [16, 14, 14, 14],
                        "post_fwd_inv_first_by_rank": [16, 14, 14, 14],
                        "inv_first_by_rank": [16, 14, 14, 14],
                        "inv_steady_by_rank": [16, 14, 14, 14],
                        "transport_fwd_by_rank": [14, 12, 12, 12],
                        "transport_inv_by_rank": [14, 12, 12, 12],
                    }
                    for ckey in (cell32, cell64)
                },
            )

            cand_nonmax = repo / "cand_nonmax"
            write_declared_suite_run(
                repo,
                cand_nonmax,
                "mini-dist",
                commit="b" * 40,
                elf_sha="c" * 64,
                gate_cell_overrides={
                    ckey: {
                        "fwd_first_by_rank": [16, 15, 14, 14],
                        "fwd_steady_by_rank": [16, 15, 14, 14],
                        "post_fwd_inv_first_by_rank": [16, 15, 14, 14],
                        "inv_first_by_rank": [16, 15, 14, 14],
                        "inv_steady_by_rank": [16, 15, 14, 14],
                        "transport_fwd_by_rank": [14, 13, 12, 12],
                        "transport_inv_by_rank": [14, 13, 12, 12],
                    }
                    for ckey in (cell32, cell64)
                },
            )
            rc_nm, l_nm = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_nonmax,
                base / "gates.json",
                cand_nonmax / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_nm, 1, l_nm)
            self.assertTrue(
                any("rank 1" in line and "total steady allocation increase" in line for line in l_nm),
                l_nm,
            )

            cand_masked = repo / "cand_masked"
            write_declared_suite_run(
                repo,
                cand_masked,
                "mini-dist",
                commit="d" * 40,
                elf_sha="f" * 64,
                gate_cell_overrides={
                    ckey: {
                        "fwd_first_by_rank": [15, 13, 13, 13],
                        "fwd_steady_by_rank": [15, 13, 13, 13],
                        "post_fwd_inv_first_by_rank": [15, 13, 13, 13],
                        "inv_first_by_rank": [15, 13, 13, 13],
                        "inv_steady_by_rank": [15, 13, 13, 13],
                        "transport_fwd_by_rank": [12, 10, 10, 10],
                        "transport_inv_by_rank": [12, 10, 10, 10],
                    }
                    for ckey in (cell32, cell64)
                },
            )
            rc_mk, l_mk = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_masked,
                base / "gates.json",
                cand_masked / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_mk, 1, l_mk)
            self.assertTrue(
                any("distributed non-transport" in line for line in l_mk),
                l_mk,
            )

    def test_distributed_warmup_non_independent_and_shape_scaling_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp)
            gates_yaml = setup_mini_repo(repo)
            oop32 = "dist-3d/dist_c2c_p2p/f64//32/32/32/1/rustfft/4"
            oop64 = "dist-3d/dist_c2c_p2p/f64//64/64/64/1/rustfft/4"
            ip32 = "dist-3d/dist_c2c_inplace_p2p/f64//32/32/32/1/rustfft/4"
            ip64 = "dist-3d/dist_c2c_inplace_p2p/f64//64/64/64/1/rustfft/4"
            base = repo / "base"
            write_declared_suite_run(repo, base, "mini-dist")

            cand_drop_oop = repo / "cand_drop_oop"
            write_declared_suite_run(
                repo,
                cand_drop_oop,
                "mini-dist",
                commit="b" * 40,
                elf_sha="c" * 64,
                gate_cell_overrides={
                    ckey: {"inv_first_independent": False, "inv_first_by_rank": None}
                    for ckey in (oop32, oop64)
                },
            )
            rc_drop, l_drop = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_drop_oop,
                base / "gates.json",
                cand_drop_oop / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_drop, 1, l_drop)
            self.assertTrue(
                any("requires independent inverse-first measurement" in line for line in l_drop),
                l_drop,
            )

            cand_upgrade_ip = repo / "cand_upgrade_ip"
            write_declared_suite_run(
                repo,
                cand_upgrade_ip,
                "mini-dist",
                commit="b" * 40,
                elf_sha="c" * 64,
                gate_cell_overrides={
                    ckey: {"inv_first_independent": True, "inv_first_by_rank": [16, 16, 16, 16]}
                    for ckey in (ip32, ip64)
                },
            )
            rc_up, l_up = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_upgrade_ip,
                base / "gates.json",
                cand_upgrade_ip / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_up, 0, l_up)

            base_upgraded = repo / "base_upgraded"
            write_declared_suite_run(
                repo,
                base_upgraded,
                "mini-dist",
                gate_cell_overrides={
                    ckey: {"inv_first_independent": True, "inv_first_by_rank": [16, 16, 16, 16]}
                    for ckey in (ip32, ip64)
                },
            )
            rc_downgrade, l_downgrade = CHECKER.evaluate(
                gates_yaml,
                base_upgraded,
                base,
                base_upgraded / "gates.json",
                base / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_downgrade, 1, l_downgrade)
            self.assertTrue(
                any("independent inverse-first measurement dropped" in line for line in l_downgrade),
                l_downgrade,
            )

            cand_pfi = repo / "cand_pfi"
            write_declared_suite_run(
                repo,
                cand_pfi,
                "mini-dist",
                commit="b" * 40,
                elf_sha="c" * 64,
                gate_cell_overrides={
                    oop32: {"post_fwd_inv_first_by_rank": [16, 16, 16, 17]},
                },
            )
            rc_pfi, l_pfi = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_pfi,
                base / "gates.json",
                cand_pfi / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_pfi, 1, l_pfi)
            self.assertTrue(
                any("post-forward inverse warmup regression" in line for line in l_pfi),
                l_pfi,
            )

            cand_scale = repo / "cand_scale"
            write_declared_suite_run(
                repo,
                cand_scale,
                "mini-dist",
                commit="b" * 40,
                elf_sha="c" * 64,
                gate_cell_overrides={
                    oop32: {
                        "fwd_first_by_rank": [16, 16, 15, 16],
                        "fwd_steady_by_rank": [16, 16, 15, 16],
                        "transport_fwd_by_rank": [14, 14, 13, 14],
                    },
                },
            )
            rc_sc, l_sc = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_scale,
                base / "gates.json",
                cand_scale / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_sc, 1, l_sc)
            self.assertTrue(
                any("shape-scaling allocation regression" in line for line in l_sc),
                l_sc,
            )

    def test_peak_bytes_runtime_waivers_and_publish_wrapper_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp)
            gates_yaml = setup_mini_repo(repo)
            base = repo / "data" / "results" / "xeon6226r-cpu" / "mini-local" / "20261207T000000Z"
            write_declared_suite_run(
                repo,
                base,
                "mini-local",
                peak_bytes=500_000,
                rustfft_samples_run0=[0.100, 0.100, 0.101, 0.099, 0.100, 0.100, 0.101],
                rustfft_samples_run1=[0.100, 0.101, 0.100, 0.099, 0.100, 0.100, 0.101],
            )

            cand_mem = repo / "cand_mem"
            write_declared_suite_run(
                repo,
                cand_mem,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                peak_bytes=515_000,
                rustfft_samples_run0=[0.100, 0.100, 0.101, 0.099, 0.100, 0.100, 0.101],
                rustfft_samples_run1=[0.100, 0.101, 0.100, 0.099, 0.100, 0.100, 0.101],
            )
            rc_mem, l_mem = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_mem,
                base / "gates.json",
                cand_mem / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_mem, 1, l_mem)
            self.assertTrue(any("peak live-byte regression" in line for line in l_mem), l_mem)

            cand_slow = (
                repo / "data" / "results" / "xeon6226r-cpu" / "mini-local" / "20261207T010000Z"
            )
            write_declared_suite_run(
                repo,
                cand_slow,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                rustfft_samples_run0=[0.120, 0.120, 0.121, 0.119, 0.120, 0.120, 0.121],
                rustfft_samples_run1=[0.120, 0.121, 0.120, 0.119, 0.120, 0.120, 0.121],
            )
            rc_pub = PUBLISHER.enforce_t0_gates(repo, [str(cand_slow)])
            self.assertEqual(rc_pub, 1)

            dash_slow = repo / "-dash-slow"
            write_declared_suite_run(
                repo,
                dash_slow,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                rustfft_samples_run0=[0.120, 0.120, 0.121, 0.119, 0.120, 0.120, 0.121],
                rustfft_samples_run1=[0.120, 0.121, 0.120, 0.119, 0.120, 0.120, 0.121],
            )
            orig_cwd = pathlib.Path.cwd()
            try:
                import os

                os.chdir(repo)
                rc_dash = PUBLISHER.enforce_t0_gates(repo, ["--", "-dash-slow"])
            finally:
                os.chdir(orig_cwd)
            self.assertEqual(rc_dash, 1)
            self.assertNotEqual(PUBLISHER.enforce_t0_gates(repo, [str(base / "run.yaml")]), 0)
            self.assertNotEqual(PUBLISHER.enforce_t0_gates(repo, [str(base), str(cand_slow)]), 0)

            cand_skip = repo / "cand_skip"
            write_declared_suite_run(
                repo,
                cand_skip,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                fftw_status="skipped",
                rustfft_samples_run0=[0.100, 0.100, 0.101, 0.099, 0.100, 0.100, 0.101],
                rustfft_samples_run1=[0.100, 0.101, 0.100, 0.099, 0.100, 0.100, 0.101],
            )
            rc_skip, _ = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_skip,
                base / "gates.json",
                cand_skip / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_skip, 1)
            rc_waived, l_waived = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_skip,
                base / "gates.json",
                cand_skip / "gates.json",
                allow_newly_skipped=[r"/fftw/"],
                repo_root=repo,
            )
            self.assertEqual(rc_waived, 0, l_waived)


if __name__ == "__main__":
    unittest.main()
