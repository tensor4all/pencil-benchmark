"""Contract tests for `scripts/check_t0_gates.py` and `scripts/publish_report.py` (`#232`)."""
from __future__ import annotations

import argparse
import contextlib
import csv
import datetime
import errno
import fcntl
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
import uuid

import yaml
from campaign_toolkit import allocation, check_generated, gen_index, report_run, validate_run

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
RECORDER = load_script_module("record_gates_script", "scripts/record_gates.py")
RUNNER = load_script_module("record_run_script", "scripts/record_run.py")
PINNER = load_script_module("pin_active_t0_script", "scripts/pin_active_t0.py")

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
    "verify_steady_allocs",
    "verify_steady_alloc_bytes",
    "verify_inv_steady_allocs",
    "verify_inv_steady_alloc_bytes",
]


def setup_mini_repo(root: pathlib.Path) -> pathlib.Path:
    (root / "benchmarks" / "suites").mkdir(parents=True, exist_ok=True)
    (root / "scripts").mkdir(parents=True, exist_ok=True)
    # The real active_t0_baselines points at runs this mini repo does not have; tests pin their own.
    gates_cfg = yaml.safe_load(GATES_YAML.read_text(encoding="utf-8"))
    gates_cfg["active_t0_baselines"] = {}
    gates_cfg["thresholds"].pop("e0_fft_memory_calibration", None)
    # The mini repo also exercises pre-cutover recordings. Opt in when testing the new rule.
    noise = gates_cfg["noise_disqualification"]
    noise.get("set_median_suites", {}).pop("pencil-local", None)
    noise.pop("legacy_two_set_local_t0", None)
    (root / "benchmarks" / "t0-gates.yaml").write_text(yaml.safe_dump(gates_cfg), encoding="utf-8")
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
                                "n": ["32x32x32", "64x64x64"],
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
    gates_dst = root / "benchmarks" / "t0-gates.yaml"
    g_doc = yaml.safe_load(gates_dst.read_text(encoding="utf-8"))
    app_map = dict(g_doc.get("approved_suite_sha256") or {})
    app_map["mini-local"] = [
        hashlib.sha256((root / "benchmarks" / "suites" / "mini-local.yaml").read_bytes()).hexdigest()
    ]
    app_map["mini-dist"] = [
        hashlib.sha256((root / "benchmarks" / "suites" / "mini-dist.yaml").read_bytes()).hexdigest()
    ]
    g_doc["approved_suite_sha256"] = app_map
    gates_dst.write_text(yaml.safe_dump(g_doc, sort_keys=False), encoding="utf-8")
    return gates_dst


def write_declared_suite_run(
    repo_root: pathlib.Path,
    run_dir: pathlib.Path,
    suite_id: str,
    *,
    commit: str = T0_SHA,
    timestamp: str = "2026-12-07T00:00:00Z",
    library_dirty: bool = False,
    gates_pinned: bool = True,
    elf_sha: str = "e" * 64,
    lock_content: bytes = b"# synthetic Cargo.lock.resolved\n",
    build_profile: str = "release",
    build_rustc: str = "rustc 1.96.0 (synthetic)",
    build_codegen_sha256: str = "9" * 64,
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
    guard_text: str | None = None,
    rustfft_samples_run0: list[float] | None = None,
    rustfft_samples_run1: list[float] | None = None,
    fftw_status: str = "ok",
    peak_bytes: int = 500_000,
    gate_cell_overrides: dict[str, dict] | None = None,
    verify_alloc_overrides: dict[str, int | str] | None = None,
    verify_alloc_bytes_overrides: dict[str, int | str] | None = None,
    observed_cpu_sets: dict[str, str] | None = None,
    gates_host_overrides: dict | None = None,
    harness_commit: str | None = None,
    measured_cpu_policies: dict[str, dict[str, str]] | None = None,
    paired_t0_dir: pathlib.Path | None = None,
    pin_t0: bool = True,
    register_active_t0: bool = True,
    t0_registration_commit: str | None = None,
    repetitions: int = 7,
    aa: int = 2,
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

    s0 = rustfft_samples_run0 or [1.00, 1.01, 0.99, 1.00, 1.01, 1.00, 0.99][:repetitions]
    if len(s0) < repetitions:
        s0 = (s0 * ((repetitions // len(s0)) + 1))[:repetitions]
    s1 = rustfft_samples_run1 or [1.00, 1.00, 1.01, 0.99, 1.00, 1.01, 1.00][:repetitions]
    if len(s1) < repetitions:
        s1 = (s1 * ((repetitions // len(s1)) + 1))[:repetitions]
    fftw_s = ([0.80, 0.80, 0.81, 0.79, 0.80, 0.80, 0.81] * ((repetitions // 7) + 1))[:repetitions]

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
                f"build.codegen_sha256={build_codegen_sha256}",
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
    guard_logs: list[str] = []
    sidecars_by_thr: dict[int, list[dict | None]] = {}
    thread_counts = sorted({int(c[9]) for c in cells})
    cpu_sets = {str(t): ("16" if t == 1 else f"16-{15 + t}") for t in thread_counts}
    cpulists = {"0": "0-15", "1": "16-31"}
    suite_file_rel = f"benchmarks/suites/{suite_id}.yaml"
    suite_src_path = repo_root / "benchmarks" / "suites" / f"{suite_id}.yaml"
    suite_sha = hashlib.sha256(suite_src_path.read_bytes()).hexdigest()
    shutil.copyfile(suite_src_path, run_dir / "suite.yaml")

    def render_guard(cset: str) -> str:
        if guard_text is not None:
            return guard_text
        return (
            f"pinned.sh: cpus={cset} idle_window=3s max_busy=0.05 retries=3\n"
            f"pinned.sh: cpus {cset} idle before and after (attempt 1)\n"
        )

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
                if rname == "fftw" and (
                    fftw_status == "skipped" or fam in ("c2c_nd_inplace", "local_transpose")
                ):
                    st = "skipped"
                else:
                    st = "ok"
                if verified_only or st == "skipped":
                    ckey_csv = CHECKER.canonical_key(c)
                    v_ov = verify_alloc_overrides or {}
                    vb_ov = verify_alloc_bytes_overrides or {}
                    g_ov = (gate_cell_overrides or {}).get(ckey_csv) or {}
                    if verified_only and st == "ok" and regime.startswith("local-"):
                        fs = sum(g_ov.get("fwd_steady_by_rank", [0]))
                        pfi_s = sum(
                            g_ov.get("post_fwd_inv_steady_by_rank", g_ov.get("inv_steady_by_rank", [0]))
                        )
                        ins = sum(g_ov.get("inv_steady_by_rank", [0]))
                        pif_s = sum(
                            g_ov.get("post_inv_fwd_steady_by_rank", g_ov.get("fwd_steady_by_rank", [0]))
                        )
                        if ckey_csv in v_ov:
                            v_alloc_str = str(v_ov[ckey_csv])
                        else:
                            v_alloc_str = str(fs + pfi_s)
                        v_inv_alloc_str = str(ins + pif_s)
                        if ckey_csv in vb_ov:
                            v_alloc_b_str = str(vb_ov[ckey_csv])
                        else:
                            fs_b = sum(
                                g_ov.get(
                                    "fwd_steady_bytes_by_rank",
                                    [64 * x for x in g_ov.get("fwd_steady_by_rank", [0])],
                                )
                            )
                            pfi_b = sum(
                                g_ov.get(
                                    "post_fwd_inv_steady_bytes_by_rank",
                                    g_ov.get(
                                        "inv_steady_bytes_by_rank",
                                        [64 * x for x in g_ov.get("inv_steady_by_rank", [0])],
                                    ),
                                )
                            )
                            v_alloc_b_str = str(
                                64 * int(v_alloc_str)
                                if (ckey_csv in v_ov and str(v_alloc_str).isdigit())
                                else (fs_b + pfi_b)
                            )
                        ins_b = sum(
                            g_ov.get(
                                "inv_steady_bytes_by_rank",
                                [64 * x for x in g_ov.get("inv_steady_by_rank", [0])],
                            )
                        )
                        pif_b = sum(
                            g_ov.get(
                                "post_inv_fwd_steady_bytes_by_rank",
                                g_ov.get(
                                    "fwd_steady_bytes_by_rank",
                                    [64 * x for x in g_ov.get("fwd_steady_by_rank", [0])],
                                ),
                            )
                        )
                        v_inv_alloc_b_str = str(ins_b + pif_b)
                    else:
                        v_alloc_str = ""
                        v_alloc_b_str = ""
                        v_inv_alloc_str = ""
                        v_inv_alloc_b_str = ""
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
                            "verify_steady_allocs": v_alloc_str,
                            "verify_steady_alloc_bytes": v_alloc_b_str,
                            "verify_inv_steady_allocs": v_inv_alloc_str,
                            "verify_inv_steady_alloc_bytes": v_inv_alloc_b_str,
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
                            "verify_steady_allocs": "",
                            "verify_steady_alloc_bytes": "",
                            "verify_inv_steady_allocs": "",
                            "verify_inv_steady_alloc_bytes": "",
                        }
                    )
        thr_key = group_cells[0][9]
        aff_path = run_dir / f"{fname}.affinity"
        aff_path.write_text(
            f"observed_cpus: {cpu_sets[thr_key]}\nplacement: declared\n", encoding="utf-8"
        )
        if not verified_only:
            sidecars_by_thr.setdefault(int(thr_key), []).append(
                allocation.read_sidecar(run_dir / fname)
            )
        g_name = f"{pathlib.Path(fname).stem}.guard"
        (run_dir / g_name).write_text(render_guard(cpu_sets[thr_key]), encoding="utf-8")
        guard_logs.append(g_name)

    for (regime, thr), group_cells in sorted(by_reg_thr.items()):
        vname = f"verify-{regime}-{thr}t.csv"
        write_group_csv(vname, group_cells, ["rustfft", "fftw"], {}, verified_only=True)
        verify_files.append(vname)

        for idx in range(aa):
            if idx == 1 and omit_second_set:
                continue
            name = f"run{idx}-{regime}-{thr}t.csv"
            order = ["rustfft", "fftw"] if idx % 2 == 0 else ["fftw", "rustfft"]
            write_group_csv(
                name, group_cells, order, {"rustfft": s0 if idx == 0 else s1, "fftw": fftw_s},
                verified_only=False,
            )
            result_files.append(name)

    alloc_record = allocation.judge(cpu_sets, sidecars_by_thr, cpulists, required="declared")
    eff_harness_commit = harness_commit
    if eff_harness_commit is None:
        if (repo_root / ".git").exists():
            import subprocess as _sp

            eff_harness_commit = _sp.run(
                ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        else:
            eff_harness_commit = "1" * 40
    all_measured_cpus = sorted(
        {c for spec in cpu_sets.values() for c in RECORDER.parse_cpu_list(spec)}
    )
    default_cpu_policies = {
        str(c): {
            "scaling_driver": "intel_pstate",
            "governor": "performance",
            "scaling_min_freq_khz": "2900000",
            "scaling_max_freq_khz": "2900000",
        }
        for c in all_measured_cpus
    }
    eff_cpu_policies = (
        measured_cpu_policies if measured_cpu_policies is not None else default_cpu_policies
    )
    (run_dir / "cpu-policies.json").write_text(
        json.dumps(eff_cpu_policies, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest: dict[str, object] = {
        "schema_version": 1,
        "suite_id": suite_id,
        "suite_file": suite_file_rel,
        "suite_sha256": suite_sha,
        "target_profile": "xeon6226r-cpu",
        "timestamp": timestamp,
        "command": f"scripts/record_run.py xeon6226r-cpu {suite_id}",
        "library": {
            "url": "https://github.com/tensor4all/pencil-rs",
            "commit": commit,
            "dirty": library_dirty,
            "features": ["system", "fftw"],
        },
        "harness": {"commit": eff_harness_commit, "dirty": False},
        "toolkit": {
            "commit": "6f2135c9f706b75732a67ed9801458604cf7f6b3",
            "dirty": False,
            "measured_path": "/tmp/campaign-toolkit",
        },
        "binary": {"path": str(run_dir / "pbench-launch"), "sha256": binary_sha},
        "build": {
            "toolchain": {"rustc": eff_tc_rustc},
        },
        "host": {
            "hostname": "xeon6226r-test",
            "cpu": "Intel(R) Xeon(R) Gold 6226R CPU @ 2.90GHz",
            "arch": "x86_64",
            "os": "Linux 6.8.0",
            "role": "development",
            "logical_cpus": 32,
            "l3": "22 MiB",
            "l3_domains": "2 x 22 MiB (16C/16T per socket)",
            "numa": {"nodes": 2, "cpulists": cpulists},
            "power": {"intel_no_turbo": "1"} if power is None else power,
        },
        "threads": {
            "counts": thread_counts,
            "pinned": True,
            "cpu_sets": cpu_sets,
            "allocation": alloc_record,
        },
        "guards": {
            "idle_window_seconds": 3,
            "max_busy_percent": 5.0,
            "attempts": 3,
            "sibling_aware": True,
            "logs": sorted(set(guard_logs)),
        },
        "timing_policy": {
            "version": 2,
            "statistic": "median",
            "repetitions": repetitions,
            "minimum_untimed_priming_ms": priming_ms,
            "row_rotation_step": 1,
        },
        "run_spec": {
            "aa": aa,
            "dtypes": spec_dtypes,
            "engines": spec_engines,
            "populations": spec_pops,
            "covers_declared_suite": covers_declared_suite,
        },
        "verification_files": verify_files,
        "result_files": result_files,
    }
    if failed_cells:
        manifest["failed_cells"] = list(failed_cells)
    (run_dir / "run.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")

    gates_cells: dict[str, dict] = {}
    overrides = gate_cell_overrides or {}
    for c in cells:
        if c[8] == "fftw" and (
            fftw_status == "skipped" or c[1] in ("c2c_nd_inplace", "local_transpose")
        ):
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
        ov = overrides.get(ckey) or {}
        if ckey in overrides:
            default_cell.update(ov)
        if "post_fwd_inv_steady_by_rank" not in ov:
            default_cell["post_fwd_inv_steady_by_rank"] = list(
                default_cell["inv_steady_by_rank"]
            )
        if not default_cell.get("inv_first_independent"):
            if "post_inv_fwd_first_by_rank" not in ov:
                default_cell["post_inv_fwd_first_by_rank"] = None
            if "post_inv_fwd_steady_by_rank" not in ov:
                default_cell["post_inv_fwd_steady_by_rank"] = None
        else:
            if "post_inv_fwd_first_by_rank" not in ov:
                default_cell["post_inv_fwd_first_by_rank"] = list(
                    default_cell["fwd_steady_by_rank"]
                )
            if "post_inv_fwd_steady_by_rank" not in ov:
                default_cell["post_inv_fwd_steady_by_rank"] = list(
                    default_cell["fwd_steady_by_rank"]
                )
        for src_k, dst_k in (
            ("fwd_first_by_rank", "fwd_first_bytes_by_rank"),
            ("fwd_steady_by_rank", "fwd_steady_bytes_by_rank"),
            ("post_fwd_inv_first_by_rank", "post_fwd_inv_first_bytes_by_rank"),
            ("post_fwd_inv_steady_by_rank", "post_fwd_inv_steady_bytes_by_rank"),
            ("inv_steady_by_rank", "inv_steady_bytes_by_rank"),
        ):
            if dst_k not in ov:
                src_v = default_cell.get(src_k)
                default_cell[dst_k] = (
                    [64 * int(x) for x in src_v]
                    if isinstance(src_v, list)
                    else src_v
                )
        for src_k, dst_k in (
            ("inv_first_by_rank", "inv_first_bytes_by_rank"),
            ("post_inv_fwd_first_by_rank", "post_inv_fwd_first_bytes_by_rank"),
            ("post_inv_fwd_steady_by_rank", "post_inv_fwd_steady_bytes_by_rank"),
        ):
            if dst_k not in ov:
                if not default_cell.get("inv_first_independent"):
                    default_cell[dst_k] = None
                else:
                    iv = default_cell.get(src_k)
                    default_cell[dst_k] = (
                        [64 * int(x) for x in iv] if isinstance(iv, list) else iv
                    )
        gates_cells[ckey] = default_cell

    gate_guard_logs: list[str] = []
    for regime, thr in sorted(by_reg_thr):
        gg = f"gates-{regime}-{thr}t.guard"
        (run_dir / gg).write_text(render_guard(cpu_sets[thr]), encoding="utf-8")
        gate_guard_logs.append(gg)

    gate_host = dict(manifest["host"])  # type: ignore[arg-type]
    if gates_host_overrides:
        gate_host.update(gates_host_overrides)

    gates_payload = {
        "schema_version": 1,
        "suite_id": suite_id,
        "suite_sha256": suite_sha,
        "library_commit": commit,
        "library_dirty": library_dirty,
        "build_profile": build_profile,
        "build_rustc": build_rustc,
        "build_codegen_sha256": build_codegen_sha256,
        "mpi_library_version": mpi_library_version,
        "mpi_library_sha256": mpi_library_sha256,
        "fftw_available": fftw_available,
        "fftw_f64_version": fftw_f64_version,
        "fftw_f64_sha256": eff_f64_sha,
        "fftw_f32_version": fftw_f32_version,
        "fftw_f32_sha256": eff_f32_sha,
        "host": gate_host,
        "measured_cpu_policies": eff_cpu_policies,
        "pinned": gates_pinned,
        "cpu_sets": cpu_sets,
        "observed_cpu_sets": observed_cpu_sets if observed_cpu_sets is not None else dict(cpu_sets),
        "guard_logs": gate_guard_logs,
        "binary_sha256": binary_sha,
        "pbench_elf_sha256": elf_sha,
        "resolved_lock_sha256": lock_sha,
        "cells": gates_cells,
    }
    (run_dir / "gates.json").write_text(
        json.dumps(gates_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if commit != T0_SHA and pin_t0:
        eff_t0_dir = paired_t0_dir
        if eff_t0_dir is None:
            gates_yaml_guess = repo_root / "benchmarks" / "t0-gates.yaml"
            sib_base = run_dir.parent / "base"
            if (sib_base / "gates.json").is_file():
                eff_t0_dir = sib_base
            elif gates_yaml_guess.is_file():
                try:
                    eff_t0_dir = CHECKER.resolve_t0_baseline_run(
                        repo_root, run_dir, gates_yaml_guess, require_pinned=False
                    )
                except Exception:  # noqa: BLE001
                    eff_t0_dir = None
        if eff_t0_dir is not None and (eff_t0_dir / "gates.json").is_file():
            pin_name = eff_t0_dir.resolve().name
            ev_sha = CHECKER.compute_t0_evidence_sha256(eff_t0_dir.resolve())
            if register_active_t0:
                gates_yaml_reg = repo_root / "benchmarks" / "t0-gates.yaml"
                if gates_yaml_reg.is_file():
                    g_reg = yaml.safe_load(gates_yaml_reg.read_text(encoding="utf-8"))
                    act_map = dict(g_reg.get("active_t0_baselines") or {})
                    prof_map = dict(act_map.get("xeon6226r-cpu") or {})
                    prof_map[suite_id] = {"run": pin_name, "evidence_sha256": ev_sha}
                    act_map["xeon6226r-cpu"] = prof_map
                    g_reg["active_t0_baselines"] = act_map
                    gates_yaml_reg.write_text(
                        yaml.safe_dump(g_reg, sort_keys=False), encoding="utf-8"
                    )
            eff_reg_commit = t0_registration_commit
            if eff_reg_commit is None and (repo_root / ".git").exists():
                try:
                    eff_reg_commit, _ = CHECKER.find_active_t0_registration_commit(
                        repo_root,
                        "HEAD",
                        "xeon6226r-cpu",
                        suite_id,
                        pin_name,
                        ev_sha,
                    )
                except Exception:  # noqa: BLE001
                    rev_p = subprocess.run(
                        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if rev_p.returncode == 0 and rev_p.stdout.strip():
                        eff_reg_commit = rev_p.stdout.strip()
            reg_launcher_line = (
                f'EXPECTED_T0_REG_COMMIT="{eff_reg_commit}"\n'
                if eff_reg_commit is not None
                else ""
            )
            pinned_launcher = (
                "#!/usr/bin/env bash\n"
                f"# commit={commit}\n"
                f'EXPECTED_ELF_SHA="{elf_sha}"\n'
                f'EXPECTED_LOCK_SHA="{lock_sha}"\n'
                f'EXPECTED_T0_RUN="{pin_name}"\n'
                f'EXPECTED_T0_EVIDENCE_SHA="{ev_sha}"\n'
                f"{reg_launcher_line}"
            ).encode("utf-8")
            pinned_bin_sha = hashlib.sha256(pinned_launcher).hexdigest()
            (run_dir / "pbench-launch").write_bytes(pinned_launcher)
            binfo_txt = (run_dir / "binary-info.txt").read_text(encoding="utf-8")
            reg_binfo_line = (
                f"t0.registration_commit={eff_reg_commit}\n"
                if eff_reg_commit is not None
                else ""
            )
            (run_dir / "binary-info.txt").write_text(
                binfo_txt
                + f"t0.baseline_run={pin_name}\n"
                + f"t0.baseline_evidence_sha256={ev_sha}\n"
                + reg_binfo_line,
                encoding="utf-8",
            )
            manifest["binary"] = {"path": str(run_dir / "pbench-launch"), "sha256": pinned_bin_sha}
            (run_dir / "run.yaml").write_text(
                yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
            )
            gates_payload["binary_sha256"] = pinned_bin_sha
            gates_payload["t0_baseline_run"] = pin_name
            gates_payload["t0_baseline_evidence_sha256"] = ev_sha
            if eff_reg_commit is not None:
                gates_payload["t0_registration_commit"] = eff_reg_commit
            (run_dir / "gates.json").write_text(
                json.dumps(gates_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            (run_dir / "t0_baseline.txt").write_text(
                CHECKER.format_t0_baseline_pin(eff_t0_dir, eff_reg_commit), encoding="utf-8"
            )
            intent_id = uuid.uuid4().hex
            ledger_path = run_dir.resolve().parent / CHECKER.PREMEASUREMENT_LEDGER_FILENAME
            start_row_d: dict[str, object] = {
                "intent_id": intent_id,
                "phase": "started",
                "recorded_at": timestamp,
                "candidate_commit": commit,
                "t0_run": pin_name,
                "t0_evidence_sha256": ev_sha,
                "reps": repetitions,
                "aa": aa,
                "prime_ms": priming_ms,
            }
            comp_row_d: dict[str, object] = {
                "intent_id": intent_id,
                "phase": "completed",
                "completed_at": timestamp,
                "candidate_run": run_dir.resolve().name,
                "candidate_commit": commit,
                "binary_sha256": pinned_bin_sha,
                "t0_run": pin_name,
                "t0_evidence_sha256": ev_sha,
            }
            if eff_reg_commit is not None:
                start_row_d["t0_registration_commit"] = eff_reg_commit
                comp_row_d["t0_registration_commit"] = eff_reg_commit
            RUNNER.append_premeasurement_ledger_row(ledger_path, start_row_d)
            RUNNER.append_premeasurement_ledger_row(ledger_path, comp_row_d)


def write_eight_set_local_run(repo: pathlib.Path, run: pathlib.Path, **kwargs) -> None:
    write_declared_suite_run(repo, run, "pencil-local", aa=8, **kwargs)
    assert CHECKER.write_set_medians(run, repo, repo / "benchmarks" / "t0-gates.yaml")


class CheckT0GatesContractTests(unittest.TestCase):
    def test_pin_active_t0_rewrites_only_its_block(self) -> None:
        text = GATES_YAML.read_text(encoding="utf-8")
        base = yaml.safe_load(text)
        entry = {"run": "20260101T000000Z", "evidence_sha256": "a" * 64}
        for active in ({"p": {"s": entry}}, {"p": {"s": entry, "t": entry}}, {}):
            out = PINNER._replace_active_t0_block(text, active)
            self.assertEqual(yaml.safe_load(out), {**base, "active_t0_baselines": active})
            comments = [ln for ln in text.splitlines() if ln.lstrip().startswith("#")]
            self.assertEqual(
                [ln for ln in out.splitlines() if ln.lstrip().startswith("#")], comments
            )
            text = out
        no_key = "schema_version: 1\n"
        self.assertEqual(
            yaml.safe_load(PINNER._replace_active_t0_block(no_key, {"p": {"s": entry}})),
            {"schema_version": 1, "active_t0_baselines": {"p": {"s": entry}}},
        )

    def test_real_declared_suite_cell_counts_and_full_local_grid(self) -> None:
        local_cells = CHECKER.declared_suite_cells(REPO_ROOT, "pencil-local")
        dist_cells = CHECKER.declared_suite_cells(REPO_ROOT, "pencil-distributed")
        self.assertEqual(len(local_cells), 184)
        self.assertEqual(len(dist_cells), 624)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            full_run = root / "full-local"
            partial_run = root / "partial-local"
            write_eight_set_local_run(REPO_ROOT, full_run)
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

    def test_published_two_set_local_t0_keeps_its_original_self_check(self) -> None:
        legacy_dir = REPO_ROOT / "data/results/xeon6226r-cpu/pencil-local/20261209T055213Z"

        def check(config=None):
            return CHECKER.evaluate(
                GATES_YAML, legacy_dir, legacy_dir, legacy_dir / "gates.json",
                legacy_dir / "gates.json", repo_root=REPO_ROOT, gates_config_override=config,
            )

        code, lines = check()
        self.assertEqual(code, 0, lines)
        config = yaml.safe_load(GATES_YAML.read_text(encoding="utf-8"))
        key = "xeon6226r-cpu/pencil-local/20261209T055213Z"
        config["noise_disqualification"]["legacy_two_set_local_t0"][key] = "0" * 64
        code, lines = check(config)
        self.assertEqual(code, 1, lines)
        self.assertIn("legacy two-set T0 evidence digest mismatch", "\n".join(lines))

    def test_new_local_t0_requires_eight_sets_and_rejects_a_busy_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            two = root / "new-two-sets"
            eight = root / "new-eight-sets"
            write_declared_suite_run(REPO_ROOT, two, "pencil-local")
            write_declared_suite_run(REPO_ROOT, eight, "pencil-local", aa=8)

            def check(run):
                gates = run / "gates.json"
                return CHECKER.evaluate(GATES_YAML, run, run, gates, gates, repo_root=REPO_ROOT)

            self.assertTrue(CHECKER.write_set_medians(two, REPO_ROOT, GATES_YAML))
            code, lines = check(two)
            self.assertEqual(code, 1, lines)
            self.assertIn("aa=2 < set_median_suites.pencil-local=8", "\n".join(lines))
            code, lines = check(eight)
            self.assertEqual(code, 1, lines)
            self.assertIn("set-medians.json", "\n".join(lines))

            guard = eight / "run3-local-1d-1t.guard"
            with guard.open("a", encoding="utf-8") as handle:
                handle.write("pinned.sh: cpus 16 busy after run (attempt 1); discarding it\n")
            self.assertTrue(CHECKER.write_set_medians(eight, REPO_ROOT, GATES_YAML))
            code, lines = check(eight)
            self.assertEqual(code, 2, lines)
            self.assertIn("post-run CPU busy violation", "\n".join(lines))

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
                failed_cells=[
                    {
                        "cell": "local-1d-1t",
                        "regime": "local-1d",
                        "threads": 1,
                        "repeat": 1,
                        "status": 1,
                        "kind": "exit",
                        "archive": "failed-local-1d-1t",
                    },
                    {
                        "cell": "local-3d-1t",
                        "regime": "local-3d",
                        "threads": 1,
                        "repeat": 1,
                        "status": 1,
                        "kind": "exit",
                        "archive": "failed-local-3d-1t",
                    },
                ],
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
                repo,
                bad_guard,
                "mini-local",
                guard_text="pinned.sh: cpus=16 idle_window=3s max_busy=0.05 retries=1\nunverified run without idle check\n",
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

            sci_ok_guard = repo / "sci_ok_guard"
            write_declared_suite_run(
                repo,
                sci_ok_guard,
                "mini-local",
                guard_text=(
                    "pinned.sh: cpus=16 idle_window=3s max_busy=5e-2 retries=3\n"
                    "pinned.sh: cpus 16 idle before and after (attempt 1)\n"
                ),
            )
            rc_sci_ok, l_sci_ok = CHECKER.evaluate(
                gates_yaml,
                sci_ok_guard,
                sci_ok_guard,
                sci_ok_guard / "gates.json",
                sci_ok_guard / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_sci_ok, 0, l_sci_ok)

            sci_bad_guard = repo / "sci_bad_guard"
            write_declared_suite_run(
                repo,
                sci_bad_guard,
                "mini-local",
                guard_text=(
                    "pinned.sh: cpus=16 idle_window=3s max_busy=6e-2 retries=3\n"
                    "pinned.sh: cpus 16 idle before and after (attempt 1)\n"
                ),
            )
            rc_sci_bad, l_sci_bad = CHECKER.evaluate(
                gates_yaml,
                sci_bad_guard,
                sci_bad_guard,
                sci_bad_guard / "gates.json",
                sci_bad_guard / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_sci_bad, 1, l_sci_bad)
            self.assertTrue(any("max_busy=6e-2 > 0.05" in line for line in l_sci_bad), l_sci_bad)

            clamped_obs_cpus = repo / "clamped_obs_cpus"
            write_declared_suite_run(
                repo,
                clamped_obs_cpus,
                "mini-dist",
                observed_cpu_sets={"4": "16-17"},
            )
            rc_clamp, l_clamp = CHECKER.evaluate(
                gates_yaml,
                clamped_obs_cpus,
                clamped_obs_cpus,
                clamped_obs_cpus / "gates.json",
                clamped_obs_cpus / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_clamp, 1, l_clamp)
            self.assertTrue(any("observed_cpu_sets" in line for line in l_clamp), l_clamp)

            equiv_obs_cpus = repo / "equiv_obs_cpus"
            write_declared_suite_run(
                repo,
                equiv_obs_cpus,
                "mini-dist",
                observed_cpu_sets={"4": "16,17,18,19"},
            )
            rc_equiv, l_equiv = CHECKER.evaluate(
                gates_yaml,
                equiv_obs_cpus,
                equiv_obs_cpus,
                equiv_obs_cpus / "gates.json",
                equiv_obs_cpus / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_equiv, 0, l_equiv)

            bad_turbo = repo / "bad_turbo"
            write_declared_suite_run(
                repo, bad_turbo, "mini-local", power={"intel_no_turbo": "0"}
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

            unpinned_gates = repo / "unpinned_gates"
            write_declared_suite_run(repo, unpinned_gates, "mini-local", gates_pinned=False)
            rc_up, l_up = CHECKER.evaluate(
                gates_yaml,
                unpinned_gates,
                unpinned_gates,
                unpinned_gates / "gates.json",
                unpinned_gates / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_up, 1, l_up)
            self.assertTrue(any("pinned=true" in line for line in l_up), l_up)

            stale_cand = repo / "stale_cand"
            write_declared_suite_run(
                repo,
                stale_cand,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                timestamp="2026-12-12T00:00:00Z",
            )
            rc_st, l_st = CHECKER.evaluate(
                gates_yaml,
                base,
                stale_cand,
                base / "gates.json",
                stale_cand / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_st, 1, l_st)
            self.assertTrue(any("paired T0 baseline age" in line for line in l_st), l_st)

            naive_ts = repo / "naive_ts"
            write_declared_suite_run(
                repo, naive_ts, "mini-local", timestamp="2026-12-07T00:00:00"
            )
            rc_nt, l_nt = CHECKER.evaluate(
                gates_yaml,
                naive_ts,
                naive_ts,
                naive_ts / "gates.json",
                naive_ts / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_nt, 1, l_nt)
            self.assertTrue(any("explicit timezone offset" in line for line in l_nt), l_nt)

            weak_guard = repo / "weak_guard"
            write_declared_suite_run(
                repo,
                weak_guard,
                "mini-local",
                guard_text=(
                    "pinned.sh: cpus=16 idle_window=1s max_busy=0.20 retries=1\n"
                    "pinned.sh: cpus 16 idle before and after (attempt 1)\n"
                ),
            )
            rc_wg, l_wg = CHECKER.evaluate(
                gates_yaml,
                weak_guard,
                weak_guard,
                weak_guard / "gates.json",
                weak_guard / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_wg, 1, l_wg)
            self.assertTrue(any("idle_window=1s" in line for line in l_wg), l_wg)

            wrong_cpu_guard = repo / "wrong_cpu_guard"
            write_declared_suite_run(
                repo,
                wrong_cpu_guard,
                "mini-local",
                guard_text=(
                    "pinned.sh: cpus=0 idle_window=3s max_busy=0.05 retries=1\n"
                    "pinned.sh: cpus 0 idle before and after (attempt 1)\n"
                ),
            )
            rc_cg, l_cg = CHECKER.evaluate(
                gates_yaml,
                wrong_cpu_guard,
                wrong_cpu_guard,
                wrong_cpu_guard / "gates.json",
                wrong_cpu_guard / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_cg, 1, l_cg)
            self.assertTrue(any("recorded cpus='0'" in line for line in l_cg), l_cg)

            sdir = repo / "data" / "results" / "xeon6226r-cpu" / "mini-local"
            t0_day1 = sdir / "20261201T000000Z"
            t0_other_rustc = sdir / "20261201T013000Z"
            t0_other_harness = sdir / "20261201T014000Z"
            cand_day1 = sdir / "20261201T020000Z"
            t0_day10 = sdir / "20261210T000000Z"
            write_declared_suite_run(
                repo, t0_day1, "mini-local", timestamp="2026-12-01T00:00:00Z"
            )
            write_declared_suite_run(
                repo,
                t0_other_rustc,
                "mini-local",
                timestamp="2026-12-01T01:30:00Z",
                build_rustc="rustc 1.97.0 (incompatible)",
            )
            write_declared_suite_run(
                repo,
                t0_other_harness,
                "mini-local",
                timestamp="2026-12-01T01:40:00Z",
            )
            mh = yaml.safe_load((t0_other_harness / "run.yaml").read_text(encoding="utf-8"))
            mh["harness"] = {"commit": "9" * 40, "dirty": False}
            (t0_other_harness / "run.yaml").write_text(
                yaml.safe_dump(mh, sort_keys=False), encoding="utf-8"
            )
            write_declared_suite_run(
                repo,
                cand_day1,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                timestamp="2026-12-01T02:00:00Z",
            )
            write_declared_suite_run(
                repo, t0_day10, "mini-local", timestamp="2026-12-10T00:00:00Z"
            )
            t0_null_gates = sdir / "20261201T015000Z"
            write_declared_suite_run(
                repo, t0_null_gates, "mini-local", timestamp="2026-12-01T01:50:00Z"
            )
            (t0_null_gates / "gates.json").write_text("null\n", encoding="utf-8")
            t0_list_manifest = sdir / "20261201T015500Z"
            t0_list_manifest.mkdir(parents=True, exist_ok=True)
            (t0_list_manifest / "run.yaml").write_text("[]\n", encoding="utf-8")
            cand_missing_pin = sdir / "20261201T020100Z"
            write_declared_suite_run(
                repo,
                cand_missing_pin,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                timestamp="2026-12-01T02:01:00Z",
                pin_t0=False,
            )
            with self.assertRaises(ValueError):
                CHECKER.resolve_t0_baseline_run(
                    repo, cand_missing_pin, gates_yaml, require_pinned=True
                )
            self.assertEqual(PUBLISHER.enforce_t0_gates(repo, [str(cand_missing_pin)]), 1)
            rc_mpin, l_mpin = CHECKER.evaluate(
                gates_yaml,
                t0_day1,
                cand_missing_pin,
                t0_day1 / "gates.json",
                cand_missing_pin / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_mpin, 1, l_mpin)
            self.assertTrue(
                any("missing pre-measurement t0_baseline.txt pin" in line for line in l_mpin),
                l_mpin,
            )
            resolved_before = CHECKER.resolve_t0_baseline_run(
                repo, cand_day1, gates_yaml, require_pinned=True
            )
            self.assertEqual(resolved_before, t0_day1)
            ext_gates = repo / "ext-cand-gates.json"
            shutil.move(str(cand_day1 / "gates.json"), str(ext_gates))
            self.assertEqual(
                CHECKER.main(
                    [
                        "--gates",
                        str(gates_yaml),
                        "--candidate-run",
                        str(cand_day1),
                        "--candidate-gates",
                        str(ext_gates),
                    ]
                ),
                0,
            )
            shutil.move(str(ext_gates), str(cand_day1 / "gates.json"))
            ext_t0_gates = repo / "ext-t0-gates.json"
            shutil.move(str(t0_day1 / "gates.json"), str(ext_t0_gates))
            self.assertEqual(
                CHECKER.main(
                    [
                        "--gates",
                        str(gates_yaml),
                        "--candidate-run",
                        str(t0_day1),
                        "--candidate-gates",
                        str(ext_t0_gates),
                    ]
                ),
                0,
            )
            shutil.move(str(ext_t0_gates), str(t0_day1 / "gates.json"))
            broken_cand = repo / "broken-yaml-cand"
            broken_cand.mkdir(parents=True, exist_ok=True)
            (broken_cand / "run.yaml").write_text(":::bad yaml\n", encoding="utf-8")
            self.assertEqual(
                CHECKER.main(
                    [
                        "--gates",
                        str(gates_yaml),
                        "--candidate-run",
                        str(broken_cand),
                    ]
                ),
                1,
            )
            self.assertEqual(
                CHECKER.main(
                    [
                        "--gates",
                        str(gates_yaml),
                        "--candidate-run",
                        str(repo / "missing-cand-dir"),
                    ]
                ),
                1,
            )
            self.assertEqual(PUBLISHER.enforce_t0_gates(repo, [str(cand_day1)]), 0)
            self.assertEqual(
                (cand_day1 / "t0_baseline.txt").read_text(encoding="utf-8"),
                CHECKER.format_t0_baseline_pin(t0_day1),
            )
            orig_t0_gates_bytes = (t0_day1 / "gates.json").read_bytes()
            mut_t0_g = json.loads(orig_t0_gates_bytes.decode("utf-8"))
            first_ck = next(iter(mut_t0_g["cells"]))
            mut_t0_g["cells"][first_ck]["plan_ms"] = 0.99
            (t0_day1 / "gates.json").write_text(json.dumps(mut_t0_g), encoding="utf-8")
            rc_t0_mut, l_t0_mut = CHECKER.evaluate(
                gates_yaml,
                t0_day1,
                cand_day1,
                t0_day1 / "gates.json",
                cand_day1 / "gates.json",
                repo_root=repo,
            )
            (t0_day1 / "gates.json").write_bytes(orig_t0_gates_bytes)
            self.assertEqual(rc_t0_mut, 1, l_t0_mut)
            self.assertTrue(
                any("evidence SHA-256" in line for line in l_t0_mut), l_t0_mut
            )
            t0_later_compat = sdir / "20261201T014500Z"
            write_declared_suite_run(
                repo, t0_later_compat, "mini-local", timestamp="2026-12-01T01:45:00Z"
            )
            self.assertEqual(
                CHECKER.resolve_t0_baseline_run(
                    repo, cand_day1, gates_yaml, require_pinned=True
                ),
                t0_day1,
            )
            rc_pin_mismatch, l_pin_mismatch = CHECKER.evaluate(
                gates_yaml,
                t0_later_compat,
                cand_day1,
                t0_later_compat / "gates.json",
                cand_day1 / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_pin_mismatch, 1, l_pin_mismatch)
            self.assertTrue(
                any("pinned to T0 baseline" in line for line in l_pin_mismatch),
                l_pin_mismatch,
            )

            no_ssha_run = repo / "no_ssha_run"
            write_declared_suite_run(repo, no_ssha_run, "mini-local")
            m_nsha = yaml.safe_load((no_ssha_run / "run.yaml").read_text(encoding="utf-8"))
            del m_nsha["suite_sha256"]
            (no_ssha_run / "run.yaml").write_text(
                yaml.safe_dump(m_nsha, sort_keys=False), encoding="utf-8"
            )
            rc_nsha, l_nsha = CHECKER.evaluate(
                gates_yaml,
                no_ssha_run,
                no_ssha_run,
                no_ssha_run / "gates.json",
                no_ssha_run / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_nsha, 1, l_nsha)
            self.assertTrue(any("suite_sha256" in line for line in l_nsha), l_nsha)

            noisy_sdir = repo / "noisy-repo"
            noisy_gates = setup_mini_repo(noisy_sdir)
            ns = noisy_sdir / "data" / "results" / "xeon6226r-cpu" / "mini-local"
            t0_noisy_compat = ns / "20261201T000000Z"
            t0_close_incompat = ns / "20261201T015000Z"
            cand_vs_noisy = ns / "20261201T020000Z"
            write_declared_suite_run(
                noisy_sdir,
                t0_noisy_compat,
                "mini-local",
                timestamp="2026-12-01T00:00:00Z",
                rustfft_samples_run0=[1.0, 2.0, 3.0, 1.0, 2.5, 0.5, 3.0],
            )
            write_declared_suite_run(
                noisy_sdir,
                t0_close_incompat,
                "mini-local",
                timestamp="2026-12-01T01:50:00Z",
            )
            m_inc = yaml.safe_load((t0_close_incompat / "run.yaml").read_text(encoding="utf-8"))
            m_inc["harness"] = {"commit": "9" * 40, "dirty": False}
            (t0_close_incompat / "run.yaml").write_text(
                yaml.safe_dump(m_inc, sort_keys=False), encoding="utf-8"
            )
            t0_close_missing_csv = ns / "20261201T015500Z"
            write_declared_suite_run(
                noisy_sdir,
                t0_close_missing_csv,
                "mini-local",
                timestamp="2026-12-01T01:55:00Z",
            )
            (t0_close_missing_csv / "run0-local-1d-1t.csv").unlink()

            t0_close_noisy_bad_vec = ns / "20261201T015800Z"
            write_declared_suite_run(
                noisy_sdir,
                t0_close_noisy_bad_vec,
                "mini-local",
                timestamp="2026-12-01T01:58:00Z",
                rustfft_samples_run0=[1.0, 2.0, 3.0, 1.0, 2.5, 0.5, 3.0],
                gate_cell_overrides={
                    "local-1d/c2c_1d/f64//63/63//1/rustfft/1": {
                        "fwd_first_by_rank": [1],
                        "fwd_first_bytes_by_rank": [0],
                    }
                },
            )
            rc_nbv, _ = CHECKER.evaluate(
                noisy_gates,
                t0_close_noisy_bad_vec,
                t0_close_noisy_bad_vec,
                t0_close_noisy_bad_vec / "gates.json",
                t0_close_noisy_bad_vec / "gates.json",
                repo_root=noisy_sdir,
            )
            self.assertEqual(rc_nbv, 1)

            t0_noisy_alloc_self = repo / "t0_noisy_alloc_self"
            write_declared_suite_run(
                repo,
                t0_noisy_alloc_self,
                "mini-local",
                timestamp="2026-12-01T01:59:00Z",
                rustfft_samples_run0=[1.0, 2.0, 3.0, 1.0, 2.5, 0.5, 3.0],
                gate_cell_overrides={
                    "local-1d/c2c_1d/f64//63/63//1/rustfft/1": {
                        "fwd_first_by_rank": [1],
                        "fwd_first_bytes_by_rank": [64],
                        "fwd_steady_by_rank": [1],
                        "fwd_steady_bytes_by_rank": [64],
                    }
                },
            )
            rc_naf, _ = CHECKER.evaluate(
                gates_yaml,
                t0_noisy_alloc_self,
                t0_noisy_alloc_self,
                t0_noisy_alloc_self / "gates.json",
                t0_noisy_alloc_self / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_naf, 2)

            write_declared_suite_run(
                noisy_sdir,
                cand_vs_noisy,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                timestamp="2026-12-01T02:00:00Z",
            )
            self.assertEqual(
                CHECKER.resolve_t0_baseline_run(
                    noisy_sdir, cand_vs_noisy, noisy_gates, require_pinned=True
                ),
                t0_noisy_compat,
            )
            self.assertEqual(
                PUBLISHER.enforce_t0_gates(noisy_sdir, [str(cand_vs_noisy)]), 2
            )
            self.assertEqual(
                (cand_vs_noisy / "t0_baseline.txt").read_text(encoding="utf-8"),
                CHECKER.format_t0_baseline_pin(t0_noisy_compat),
            )

            no_shop_repo = repo / "no-baseline-shop-repo"
            no_shop_gates = setup_mini_repo(no_shop_repo)
            nss = no_shop_repo / "data" / "results" / "xeon6226r-cpu" / "mini-local"
            t0_old_pass = nss / "20261201T000000Z"
            t0_paired_noisy = nss / "20261201T015000Z"
            cand_paired = nss / "20261201T020000Z"
            t0_post_hoc = nss / "20261201T021000Z"
            write_declared_suite_run(
                no_shop_repo, t0_old_pass, "mini-local", timestamp="2026-12-01T00:00:00Z"
            )
            write_declared_suite_run(
                no_shop_repo,
                t0_paired_noisy,
                "mini-local",
                timestamp="2026-12-01T01:50:00Z",
                rustfft_samples_run0=[1.0, 2.0, 3.0, 1.0, 2.5, 0.5, 3.0],
            )
            write_declared_suite_run(
                no_shop_repo,
                cand_paired,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                timestamp="2026-12-01T02:00:00Z",
            )
            self.assertEqual(
                CHECKER.resolve_t0_baseline_run(
                    no_shop_repo, cand_paired, no_shop_gates, require_pinned=True
                ),
                t0_paired_noisy,
            )
            self.assertEqual(
                PUBLISHER.enforce_t0_gates(no_shop_repo, [str(cand_paired)]), 2
            )
            self.assertEqual(
                (cand_paired / "t0_baseline.txt").read_text(encoding="utf-8"),
                CHECKER.format_t0_baseline_pin(t0_paired_noisy),
            )
            write_declared_suite_run(
                no_shop_repo, t0_post_hoc, "mini-local", timestamp="2026-12-01T02:10:00Z"
            )
            self.assertEqual(
                PUBLISHER.enforce_t0_gates(no_shop_repo, [str(cand_paired)]), 2
            )
            orig_pin_txt = (cand_paired / "t0_baseline.txt").read_text(encoding="utf-8")
            (cand_paired / "t0_baseline.txt").write_text(
                CHECKER.format_t0_baseline_pin(t0_old_pass), encoding="utf-8"
            )
            rc_swap_pin, l_swap_pin = CHECKER.evaluate(
                no_shop_gates,
                t0_old_pass,
                cand_paired,
                t0_old_pass / "gates.json",
                cand_paired / "gates.json",
                repo_root=no_shop_repo,
            )
            (cand_paired / "t0_baseline.txt").write_text(orig_pin_txt, encoding="utf-8")
            self.assertEqual(rc_swap_pin, 1, l_swap_pin)
            self.assertTrue(
                any(
                    "active_t0_baselines" in line or "EXPECTED_T0_RUN" in line
                    for line in l_swap_pin
                ),
                l_swap_pin,
            )
            cand_after_pinned = nss / "20261201T020500Z"
            write_declared_suite_run(
                no_shop_repo,
                cand_after_pinned,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                timestamp="2026-12-01T02:05:00Z",
                paired_t0_dir=t0_post_hoc,
            )
            rc_after, l_after = CHECKER.evaluate(
                no_shop_gates,
                t0_post_hoc,
                cand_after_pinned,
                t0_post_hoc / "gates.json",
                cand_after_pinned / "gates.json",
                repo_root=no_shop_repo,
            )
            self.assertEqual(rc_after, 1, l_after)
            self.assertTrue(
                any(
                    "was recorded after candidate" in line
                    or "precedes T0 completion timestamp" in line
                    for line in l_after
                ),
                l_after,
            )
            g_restore_ns = yaml.safe_load(no_shop_gates.read_text(encoding="utf-8"))
            g_restore_ns["active_t0_baselines"]["xeon6226r-cpu"]["mini-local"] = {
                "run": t0_paired_noisy.name,
                "evidence_sha256": CHECKER.compute_t0_evidence_sha256(t0_paired_noisy),
            }
            no_shop_gates.write_text(
                yaml.safe_dump(g_restore_ns, sort_keys=False), encoding="utf-8"
            )

            import subprocess

            drifted_repo = repo / "drifted-suite-repo"
            drifted_gates = setup_mini_repo(drifted_repo)
            shutil.copyfile(
                REPO_ROOT / "benchmarks" / "campaign.yaml",
                drifted_repo / "benchmarks" / "campaign.yaml",
            )
            subprocess.run(["git", "-C", str(drifted_repo), "init", "-q", "-b", "main"], check=True)
            subprocess.run(
                ["git", "-C", str(drifted_repo), "config", "user.email", "ci@example.com"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(drifted_repo), "config", "user.name", "CI"], check=True
            )
            def git_env_at(iso_ts: str) -> dict[str, str]:
                return {
                    **os.environ,
                    "GIT_AUTHOR_DATE": iso_ts,
                    "GIT_COMMITTER_DATE": iso_ts,
                }

            subprocess.run(["git", "-C", str(drifted_repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(drifted_repo), "commit", "-q", "-m", "v1 suite"],
                check=True,
                env=git_env_at("2026-12-07T00:00:00Z"),
            )
            v1_suite_head = subprocess.run(
                ["git", "-C", str(drifted_repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            drifted_suite_path = drifted_repo / "benchmarks" / "suites" / "mini-local.yaml"
            v1_suite_sha = hashlib.sha256(drifted_suite_path.read_bytes()).hexdigest()
            drifted_sdir = (
                drifted_repo / "data" / "results" / "xeon6226r-cpu" / "mini-local"
            )
            hist_base = drifted_sdir / "hist_base"
            write_declared_suite_run(
                drifted_repo,
                hist_base,
                "mini-local",
                timestamp="2026-12-07T00:01:00Z",
                harness_commit=v1_suite_head,
            )
            self.assertEqual(
                PINNER.main([str(hist_base), "--gates", str(drifted_gates)]), 0
            )
            subprocess.run(
                ["git", "-C", str(drifted_repo), "add", "benchmarks/t0-gates.yaml"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(drifted_repo), "commit", "-q", "-m", "pin hist_base on main"],
                check=True,
                env=git_env_at("2026-12-07T00:02:00Z"),
            )
            v1_head = subprocess.run(
                ["git", "-C", str(drifted_repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            hist_cand = drifted_sdir / "hist_cand"
            write_declared_suite_run(
                drifted_repo,
                hist_cand,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                timestamp="2026-12-07T00:05:00Z",
                harness_commit=v1_head,
                paired_t0_dir=hist_base,
                register_active_t0=False,
            )
            forged_t0_b = drifted_repo / "forged_t0_b"
            forged_cand = drifted_repo / "forged_cand"
            write_declared_suite_run(
                drifted_repo,
                forged_t0_b,
                "mini-local",
                timestamp="2026-12-07T00:10:00Z",
                harness_commit=v1_suite_head,
            )
            write_declared_suite_run(
                drifted_repo,
                forged_cand,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                timestamp="2026-12-07T00:20:00Z",
                harness_commit=v1_suite_head,
                paired_t0_dir=forged_t0_b,
                register_active_t0=True,
            )
            rc_forged_swap, l_forged_swap = CHECKER.evaluate(
                drifted_gates,
                forged_t0_b,
                forged_cand,
                forged_t0_b / "gates.json",
                forged_cand / "gates.json",
                repo_root=drifted_repo,
                trusted_gates_ref=v1_head,
            )
            self.assertEqual(rc_forged_swap, 1, l_forged_swap)
            self.assertTrue(
                any("active_t0_baselines" in line for line in l_forged_swap),
                l_forged_swap,
            )
            camp_txt = (drifted_repo / "benchmarks" / "campaign.yaml").read_text(encoding="utf-8")
            (drifted_repo / "benchmarks" / "campaign.yaml").write_text(
                camp_txt.replace("prime_ms: 250", "prime_ms: 10"),
                encoding="utf-8",
            )
            short_prime_t0 = drifted_repo / "short_prime_t0"
            write_declared_suite_run(
                drifted_repo,
                short_prime_t0,
                "mini-local",
                harness_commit=v1_suite_head,
                priming_ms=50,
            )
            rc_sprime, l_sprime = CHECKER.evaluate(
                drifted_gates,
                short_prime_t0,
                short_prime_t0,
                short_prime_t0 / "gates.json",
                short_prime_t0 / "gates.json",
                repo_root=drifted_repo,
                trusted_gates_ref=v1_head,
            )
            (drifted_repo / "benchmarks" / "campaign.yaml").write_text(camp_txt, encoding="utf-8")
            self.assertEqual(rc_sprime, 1, l_sprime)
            self.assertTrue(
                any("minimum_untimed_priming_ms=50 < declared 250 ms" in line for line in l_sprime),
                l_sprime,
            )
            s_shrunk = yaml.safe_load(drifted_suite_path.read_text(encoding="utf-8"))
            s_shrunk["runs"][0]["populations"][1]["n"] = ["32x32x32"]
            drifted_suite_path.write_text(
                yaml.safe_dump(s_shrunk, sort_keys=False), encoding="utf-8"
            )
            subprocess.run(
                ["git", "-C", str(drifted_repo), "add", "benchmarks/suites/mini-local.yaml"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(drifted_repo), "commit", "-q", "-m", "shrunk experiment"],
                check=True,
                env=git_env_at("2026-12-07T00:06:00Z"),
            )
            shrunk_base = drifted_repo / "shrunk_base"
            shrunk_cand = drifted_repo / "shrunk_cand"
            write_declared_suite_run(drifted_repo, shrunk_base, "mini-local")
            write_declared_suite_run(
                drifted_repo,
                shrunk_cand,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                paired_t0_dir=shrunk_base,
            )
            s_v2 = yaml.safe_load(
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(drifted_repo),
                        "show",
                        f"{v1_suite_head}:benchmarks/suites/mini-local.yaml",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
            )
            s_v2["runs"][0]["populations"][1]["n"].append("96x96x96")
            drifted_suite_path.write_text(
                "# edited comment and added shape\n" + yaml.safe_dump(s_v2, sort_keys=False),
                encoding="utf-8",
            )
            dg_cfg = yaml.safe_load(drifted_gates.read_text(encoding="utf-8"))
            dg_cfg["approved_suite_sha256"] = {"mini-local": [v1_suite_sha]}
            dg_cfg["active_t0_baselines"] = {
                "xeon6226r-cpu": {
                    "mini-local": {
                        "run": hist_base.name,
                        "evidence_sha256": CHECKER.compute_t0_evidence_sha256(hist_base),
                    }
                }
            }
            drifted_gates.write_text(
                yaml.safe_dump(dg_cfg, sort_keys=False), encoding="utf-8"
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(drifted_repo),
                    "add",
                    "benchmarks/suites/mini-local.yaml",
                    "benchmarks/t0-gates.yaml",
                ],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(drifted_repo), "commit", "-q", "-m", "v2 suite"],
                check=True,
                env=git_env_at("2026-12-07T00:08:00Z"),
            )
            rc_shrunk, l_shrunk = CHECKER.evaluate(
                drifted_gates,
                shrunk_base,
                shrunk_cand,
                shrunk_base / "gates.json",
                shrunk_cand / "gates.json",
                repo_root=drifted_repo,
            )
            self.assertEqual(rc_shrunk, 1, l_shrunk)
            self.assertTrue(
                any("approved_suite_sha256" in line for line in l_shrunk), l_shrunk
            )
            shrunk_suite_sha = hashlib.sha256(
                (shrunk_base / "suite.yaml").read_bytes()
            ).hexdigest()
            self_app_cfg = yaml.safe_load(drifted_gates.read_text(encoding="utf-8"))
            self_app_cfg["approved_suite_sha256"] = {
                "mini-local": [v1_suite_sha, shrunk_suite_sha]
            }
            drifted_gates.write_text(
                yaml.safe_dump(self_app_cfg, sort_keys=False), encoding="utf-8"
            )
            rc_trusted_ref, l_trusted_ref = CHECKER.evaluate(
                drifted_gates,
                shrunk_base,
                shrunk_cand,
                shrunk_base / "gates.json",
                shrunk_cand / "gates.json",
                repo_root=drifted_repo,
                trusted_gates_ref=v1_head,
            )
            self.assertEqual(rc_trusted_ref, 1, l_trusted_ref)
            self.assertTrue(
                any("approved_suite_sha256" in line for line in l_trusted_ref),
                l_trusted_ref,
            )
            rc_arch, l_arch = CHECKER.evaluate(
                drifted_gates,
                hist_base,
                hist_cand,
                hist_base / "gates.json",
                hist_cand / "gates.json",
                repo_root=drifted_repo,
                trusted_gates_ref=v1_head,
            )
            self.assertEqual(rc_arch, 0, l_arch)
            (hist_base / "suite.yaml").unlink()
            (hist_cand / "suite.yaml").unlink()
            rc_unlink_unpinned, l_unlink_unpinned = CHECKER.evaluate(
                drifted_gates,
                hist_base,
                hist_cand,
                hist_base / "gates.json",
                hist_cand / "gates.json",
                repo_root=drifted_repo,
            )
            self.assertEqual(rc_unlink_unpinned, 1, l_unlink_unpinned)
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(drifted_repo),
                    "checkout",
                    v1_suite_head,
                    "--",
                    "benchmarks/suites/mini-local.yaml",
                ],
                check=True,
            )
            legacy_base = drifted_repo / "legacy_base"
            legacy_cand = drifted_repo / "legacy_cand"
            write_declared_suite_run(
                drifted_repo,
                legacy_base,
                "mini-local",
                timestamp="2026-12-07T00:09:00Z",
                harness_commit=v1_suite_head,
            )
            (legacy_base / "suite.yaml").unlink()
            self_app_cfg["active_t0_baselines"] = {
                "xeon6226r-cpu": {
                    "mini-local": {
                        "run": legacy_base.name,
                        "evidence_sha256": CHECKER.compute_t0_evidence_sha256(legacy_base),
                    }
                }
            }
            drifted_gates.write_text(
                yaml.safe_dump(self_app_cfg, sort_keys=False), encoding="utf-8"
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(drifted_repo),
                    "add",
                    "benchmarks/suites/mini-local.yaml",
                    "benchmarks/t0-gates.yaml",
                ],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(drifted_repo), "commit", "-q", "-m", "pin legacy_base"],
                check=True,
                env=git_env_at("2026-12-07T00:10:00Z"),
            )
            legacy_reg_head = subprocess.run(
                ["git", "-C", str(drifted_repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            write_declared_suite_run(
                drifted_repo,
                legacy_cand,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                timestamp="2026-12-07T00:12:00Z",
                harness_commit=legacy_reg_head,
                paired_t0_dir=legacy_base,
                register_active_t0=False,
            )
            (legacy_cand / "suite.yaml").unlink()
            drifted_suite_path.write_text(
                "# edited comment and added shape\n" + yaml.safe_dump(s_v2, sort_keys=False),
                encoding="utf-8",
            )
            rc_git, l_git = CHECKER.evaluate(
                drifted_gates,
                legacy_base,
                legacy_cand,
                legacy_base / "gates.json",
                legacy_cand / "gates.json",
                repo_root=drifted_repo,
            )
            self.assertEqual(rc_git, 0, l_git)

            cand_cpu16_freq_drift = repo / "cand_cpu16_freq_drift"
            write_declared_suite_run(
                repo,
                cand_cpu16_freq_drift,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                paired_t0_dir=t0_day1,
                measured_cpu_policies={
                    "16": {
                        "scaling_driver": "intel_pstate",
                        "governor": "performance",
                        "scaling_min_freq_khz": "2400000",
                        "scaling_max_freq_khz": "2400000",
                    }
                },
            )
            rc_cpup, l_cpup = CHECKER.evaluate(
                gates_yaml,
                t0_day1,
                cand_cpu16_freq_drift,
                t0_day1 / "gates.json",
                cand_cpu16_freq_drift / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_cpup, 1, l_cpup)
            self.assertTrue(
                any("gates.measured_cpu_policies mismatch" in line for line in l_cpup),
                l_cpup,
            )
            (cand_cpu16_freq_drift / "cpu-policies.json").unlink()
            rc_no_cpup, l_no_cpup = CHECKER.evaluate(
                gates_yaml,
                t0_day1,
                cand_cpu16_freq_drift,
                t0_day1 / "gates.json",
                cand_cpu16_freq_drift / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_no_cpup, 1, l_no_cpup)
            self.assertTrue(
                any("missing timed CPU policy witness" in line for line in l_no_cpup),
                l_no_cpup,
            )
            ov_proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "record_gates.py"),
                    "pencil-local",
                    "--binary",
                    str(t0_day1 / "pbench-launch"),
                    "--run-dir",
                    str(t0_day1),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(ov_proc.returncode, 0)
            self.assertIn("refusing to overwrite existing", ov_proc.stderr)
            ext_out_proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "record_gates.py"),
                    "pencil-local",
                    "--binary",
                    str(t0_day1 / "pbench-launch"),
                    "--run-dir",
                    str(t0_day1),
                    "--out",
                    str(repo / "fresh-external-gates.json"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(ext_out_proc.returncode, 0)
            self.assertIn("cannot be combined with external --out", ext_out_proc.stderr)
            standalone_ov_proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "record_gates.py"),
                    "pencil-local",
                    "--unpinned",
                    "--binary",
                    str(t0_day1 / "pbench-launch"),
                    "--out",
                    str(t0_day1 / "gates.json"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(standalone_ov_proc.returncode, 0)
            self.assertIn("refusing to overwrite existing", standalone_ov_proc.stderr)
            cand_empty_cpupol = repo / "cand_empty_cpupol"
            write_declared_suite_run(
                repo,
                cand_empty_cpupol,
                "mini-local",
                measured_cpu_policies={"16": {}},
            )
            rc_ecp, l_ecp = CHECKER.evaluate(
                gates_yaml,
                cand_empty_cpupol,
                cand_empty_cpupol,
                cand_empty_cpupol / "gates.json",
                cand_empty_cpupol / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_ecp, 1, l_ecp)
            self.assertTrue(
                any("missing required cpufreq 'governor'" in line for line in l_ecp),
                l_ecp,
            )
            (cand_cpu16_freq_drift / "gates.json").unlink()
            partial_art_proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "record_gates.py"),
                    "pencil-local",
                    "--binary",
                    str(t0_day1 / "pbench-launch"),
                    "--run-dir",
                    str(cand_cpu16_freq_drift),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(partial_art_proc.returncode, 0)
            self.assertIn("refusing to overwrite existing run artifact", partial_art_proc.stderr)
            fresh_no_pol_dir = repo / "fresh_no_pol_dir"
            fresh_no_pol_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cand_cpu16_freq_drift / "run.yaml", fresh_no_pol_dir / "run.yaml")
            no_pol_proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "record_gates.py"),
                    "pencil-local",
                    "--binary",
                    str(t0_day1 / "pbench-launch"),
                    "--run-dir",
                    str(fresh_no_pol_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(no_pol_proc.returncode, 0)
            self.assertIn("missing", no_pol_proc.stderr)
            self.assertIn("cpu-policies.json", no_pol_proc.stderr)

            t0_zero_peak = repo / "t0_zero_peak"
            write_declared_suite_run(repo, t0_zero_peak, "mini-local", peak_bytes=0)
            rc_zpk, l_zpk = CHECKER.evaluate(
                gates_yaml,
                t0_zero_peak,
                t0_zero_peak,
                t0_zero_peak / "gates.json",
                t0_zero_peak / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_zpk, 1, l_zpk)
            self.assertTrue(
                any("max_rank_peak_live_bytes=0 must be positive" in line for line in l_zpk),
                l_zpk,
            )

            import datetime

            shutil.copyfile(
                REPO_ROOT / "benchmarks" / "campaign.yaml",
                no_shop_repo / "benchmarks" / "campaign.yaml",
            )
            t0_newer_9rep = nss / "20261201T015500Z"
            write_declared_suite_run(
                no_shop_repo,
                t0_newer_9rep,
                "mini-local",
                timestamp="2026-12-01T01:55:00Z",
                repetitions=9,
            )
            exp_arg, fwd_args = RUNNER.extract_t0_baseline_arg(
                ["xeon6226r-cpu", "mini-local", "--t0-baseline", "20261201T015000Z", "--no-publish"]
            )
            self.assertEqual(exp_arg, "20261201T015000Z")
            self.assertEqual(fwd_args, ["xeon6226r-cpu", "mini-local", "--no-publish"])
            m_paired = yaml.safe_load((t0_paired_noisy / "run.yaml").read_text(encoding="utf-8"))
            g_paired = json.loads((t0_paired_noisy / "gates.json").read_text(encoding="utf-8"))
            chosen_pre, chosen_ev_sha, chosen_reg_cm = RUNNER.select_premeasurement_t0_baseline(
                no_shop_repo,
                CHECKER,
                RECORDER,
                "xeon6226r-cpu",
                "mini-local",
                T0_SHA,
                None,
                g_paired["measured_cpu_policies"],
                candidate_args=["xeon6226r-cpu", "mini-local"],
                now_utc=datetime.datetime.fromisoformat("2026-12-01T02:00:00+00:00"),
                live_host=m_paired["host"],
                live_rustc_first=g_paired["build_rustc"],
            )
            self.assertEqual(chosen_pre, t0_paired_noisy.resolve())
            self.assertEqual(chosen_ev_sha, CHECKER.compute_t0_evidence_sha256(t0_paired_noisy))
            self.assertIsNone(chosen_reg_cm)
            with self.assertRaises(SystemExit) as mismatch_9rep_exc:
                RUNNER.select_premeasurement_t0_baseline(
                    no_shop_repo,
                    CHECKER,
                    RECORDER,
                    "xeon6226r-cpu",
                    "mini-local",
                    T0_SHA,
                    None,
                    g_paired["measured_cpu_policies"],
                    candidate_args=["xeon6226r-cpu", "mini-local", "--reps", "9"],
                    now_utc=datetime.datetime.fromisoformat("2026-12-01T02:00:00+00:00"),
                    live_host=m_paired["host"],
                    live_rustc_first=g_paired["build_rustc"],
                )
            self.assertIn("repetitions=7 != candidate --reps=9", str(mismatch_9rep_exc.exception))
            self.assertEqual(
                PINNER.main([str(t0_newer_9rep), "--gates", str(no_shop_gates)]), 0
            )
            chosen_9rep, _, _ = RUNNER.select_premeasurement_t0_baseline(
                no_shop_repo,
                CHECKER,
                RECORDER,
                "xeon6226r-cpu",
                "mini-local",
                T0_SHA,
                None,
                g_paired["measured_cpu_policies"],
                candidate_args=["xeon6226r-cpu", "mini-local", "--reps", "9"],
                now_utc=datetime.datetime.fromisoformat("2026-12-01T02:00:00+00:00"),
                live_host=m_paired["host"],
                live_rustc_first=g_paired["build_rustc"],
            )
            self.assertEqual(chosen_9rep, t0_newer_9rep.resolve())

            post_busy_run = repo / "post_busy_run"
            write_declared_suite_run(
                repo,
                post_busy_run,
                "mini-local",
                guard_text=(
                    "pinned.sh: cpus=16 idle_window=3s max_busy=0.05 retries=3\n"
                    "pinned.sh: cpus 16 busy after run (attempt 1); discarding it\n"
                    "pinned.sh: cpus 16 idle before and after (attempt 2)\n"
                ),
            )
            rc_pbr, l_pbr = CHECKER.evaluate(
                gates_yaml,
                post_busy_run,
                post_busy_run,
                post_busy_run / "gates.json",
                post_busy_run / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_pbr, 2, l_pbr)
            self.assertTrue(
                any("post-run CPU busy violation" in line for line in l_pbr), l_pbr
            )
            shutil.copyfile(
                REPO_ROOT / "benchmarks" / "suites" / "pencil-distributed.yaml",
                no_shop_repo / "benchmarks" / "suites" / "pencil-distributed.yaml",
            )
            with self.assertRaises(SystemExit) as bad_order_exc:
                RUNNER.select_premeasurement_t0_baseline(
                    no_shop_repo,
                    CHECKER,
                    RECORDER,
                    "xeon6226r-cpu",
                    "pencil-distributed",
                    T0_SHA,
                    None,
                    g_paired["measured_cpu_policies"],
                    candidate_args=[
                        "xeon6226r-cpu",
                        "pencil-distributed",
                        "--threads",
                        "6,4,1",
                    ],
                )
            self.assertIn("in order", str(bad_order_exc.exception))

            fake_fs = repo / "fake-sysfs"
            cpu16_cf = fake_fs / "sys" / "devices" / "system" / "cpu" / "cpu16" / "cpufreq"
            cpu16_cf.mkdir(parents=True, exist_ok=True)
            (cpu16_cf / "scaling_driver").write_text("intel_pstate\n", encoding="utf-8")
            (cpu16_cf / "scaling_governor").write_text("performance\n", encoding="utf-8")
            (cpu16_cf / "scaling_max_freq").write_text("2900000\n", encoding="utf-8")
            collected_cf = RECORDER.collect_measured_cpu_policies({16, 17}, fake_fs)
            self.assertEqual(
                collected_cf,
                {
                    "16": {
                        "scaling_driver": "intel_pstate",
                        "governor": "performance",
                        "scaling_max_freq_khz": "2900000",
                    },
                    "17": {},
                },
            )

            gates_bad_ssha = repo / "gates_bad_ssha"
            write_declared_suite_run(repo, gates_bad_ssha, "mini-local")
            g_bsha = json.loads((gates_bad_ssha / "gates.json").read_text(encoding="utf-8"))
            g_bsha["suite_sha256"] = "0" * 64
            (gates_bad_ssha / "gates.json").write_text(
                json.dumps(g_bsha), encoding="utf-8"
            )
            rc_bsha, l_bsha = CHECKER.evaluate(
                gates_yaml,
                gates_bad_ssha,
                gates_bad_ssha,
                gates_bad_ssha / "gates.json",
                gates_bad_ssha / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_bsha, 1, l_bsha)
            self.assertTrue(
                any("gates.json suite_sha256" in line for line in l_bsha), l_bsha
            )

    def test_local_allocation_regressions_fail_with_exit_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp)
            gates_yaml = setup_mini_repo(repo)
            base, cand_1d = repo / "base", repo / "cand_1d"
            write_declared_suite_run(repo, base, "mini-local")
            cell_1d = "local-1d/c2c_1d/f64//63/63//1/rustfft/1"
            nd32 = "local-3d/c2c_nd_inplace/f64//32/32/32/1/rustfft/1"
            nd64 = "local-3d/c2c_nd_inplace/f64//64/64/64/1/rustfft/1"
            write_declared_suite_run(
                repo,
                cand_1d,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                gate_cell_overrides={cell_1d: {"inv_first_by_rank": [1]}},
            )
            rc, lines = CHECKER.evaluate(
                gates_yaml, base, cand_1d, base / "gates.json", cand_1d / "gates.json", repo_root=repo
            )
            self.assertEqual(rc, 1, lines)
            self.assertTrue(any("local first-call allocation regression" in line for line in lines), lines)

            t0_bad_nd = repo / "t0_bad_nd"
            write_declared_suite_run(
                repo,
                t0_bad_nd,
                "mini-local",
                gate_cell_overrides={nd32: {"fwd_first_by_rank": [1]}},
            )
            rc_t0, l_t0 = CHECKER.evaluate(
                gates_yaml,
                t0_bad_nd,
                t0_bad_nd,
                t0_bad_nd / "gates.json",
                t0_bad_nd / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_t0, 1, l_t0)

            cand_nd_const = repo / "cand_nd_const"
            write_declared_suite_run(
                repo,
                cand_nd_const,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                gate_cell_overrides={
                    ck: {
                        "fwd_first_by_rank": [4],
                        "fwd_steady_by_rank": [2],
                        "post_fwd_inv_first_by_rank": [2],
                        "inv_first_by_rank": [4],
                        "inv_steady_by_rank": [2],
                    }
                    for ck in (nd32, nd64)
                },
            )
            rc_const, l_const = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_nd_const,
                base / "gates.json",
                cand_nd_const / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_const, 0, l_const)

            cand_nd_scaling = repo / "cand_nd_scaling"
            write_declared_suite_run(
                repo,
                cand_nd_scaling,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                gate_cell_overrides={
                    nd32: {"fwd_first_by_rank": [4], "fwd_steady_by_rank": [2]},
                    nd64: {"fwd_first_by_rank": [5], "fwd_steady_by_rank": [3]},
                },
            )
            rc_nsc, l_nsc = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_nd_scaling,
                base / "gates.json",
                cand_nd_scaling / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_nsc, 1, l_nsc)
            self.assertTrue(
                any("local ND shape-scaling allocation regression" in line for line in l_nsc),
                l_nsc,
            )

            cand_nd_oneshape = repo / "cand_nd_oneshape"
            write_declared_suite_run(
                repo,
                cand_nd_oneshape,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                fftw_status="skipped",
                gate_cell_overrides={
                    nd32: {"fwd_first_by_rank": [4], "fwd_steady_by_rank": [2]},
                    nd64: {"fwd_first_by_rank": [4], "fwd_steady_by_rank": [2]},
                },
            )
            g_one = json.loads((cand_nd_oneshape / "gates.json").read_text(encoding="utf-8"))
            del g_one["cells"][nd64]
            (cand_nd_oneshape / "gates.json").write_text(json.dumps(g_one), encoding="utf-8")
            for csv_name in ("verify-local-3d-1t.csv", "run0-local-3d-1t.csv", "run1-local-3d-1t.csv"):
                with (cand_nd_oneshape / csv_name).open(encoding="utf-8") as h_in:
                    rows = list(csv.DictReader(h_in))
                with (cand_nd_oneshape / csv_name).open("w", newline="", encoding="utf-8") as h:
                    w = csv.DictWriter(h, fieldnames=CSV_COLUMNS)
                    w.writeheader()
                    for r in rows:
                        if r["family"] == "c2c_nd_inplace" and r["m"] == "64":
                            r["status"] = "skipped"
                            r["note"] = "waived"
                            r["total_ms"] = ""
                            r["per_item_us"] = ""
                            r["samples_ms"] = ""
                            r["verify_steady_allocs"] = ""
                            r["verify_steady_alloc_bytes"] = ""
                            r["verify_inv_steady_allocs"] = ""
                            r["verify_inv_steady_alloc_bytes"] = ""
                        w.writerow(r)
            rc_one, l_one = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_nd_oneshape,
                base / "gates.json",
                cand_nd_oneshape / "gates.json",
                allow_newly_skipped=[r"c2c_nd_inplace", r"/fftw/"],
                repo_root=repo,
            )
            self.assertEqual(rc_one, 1, l_one)
            self.assertTrue(
                any("requires at least 2 active shapes" in line for line in l_one),
                l_one,
            )

            cand_nd_zeroshape = repo / "cand_nd_zeroshape"
            write_declared_suite_run(
                repo,
                cand_nd_zeroshape,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                fftw_status="skipped",
            )
            g_zero = json.loads((cand_nd_zeroshape / "gates.json").read_text(encoding="utf-8"))
            del g_zero["cells"][nd32]
            del g_zero["cells"][nd64]
            (cand_nd_zeroshape / "gates.json").write_text(json.dumps(g_zero), encoding="utf-8")
            for csv_name in ("verify-local-3d-1t.csv", "run0-local-3d-1t.csv", "run1-local-3d-1t.csv"):
                with (cand_nd_zeroshape / csv_name).open(encoding="utf-8") as h_in:
                    rows = list(csv.DictReader(h_in))
                with (cand_nd_zeroshape / csv_name).open("w", newline="", encoding="utf-8") as h:
                    w = csv.DictWriter(h, fieldnames=CSV_COLUMNS)
                    w.writeheader()
                    for r in rows:
                        if r["family"] == "c2c_nd_inplace":
                            r["status"] = "skipped"
                            r["note"] = "waived"
                            r["total_ms"] = ""
                            r["per_item_us"] = ""
                            r["samples_ms"] = ""
                            r["verify_steady_allocs"] = ""
                            r["verify_steady_alloc_bytes"] = ""
                            r["verify_inv_steady_allocs"] = ""
                            r["verify_inv_steady_alloc_bytes"] = ""
                        w.writerow(r)
            rc_zero, l_zero = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_nd_zeroshape,
                base / "gates.json",
                cand_nd_zeroshape / "gates.json",
                allow_newly_skipped=[r"c2c_nd_inplace", r"/fftw/"],
                repo_root=repo,
            )
            self.assertEqual(rc_zero, 1, l_zero)
            self.assertTrue(
                any("requires at least 2 active shapes" in line for line in l_zero),
                l_zero,
            )

            cand_nd_first_scaling = repo / "cand_nd_first_scaling"
            write_declared_suite_run(
                repo,
                cand_nd_first_scaling,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                gate_cell_overrides={
                    nd32: {
                        "fwd_first_by_rank": [4],
                        "fwd_steady_by_rank": [2],
                        "post_fwd_inv_first_by_rank": [2],
                        "inv_first_by_rank": [4],
                        "inv_steady_by_rank": [2],
                    },
                    nd64: {
                        "fwd_first_by_rank": [7],
                        "fwd_steady_by_rank": [2],
                        "post_fwd_inv_first_by_rank": [2],
                        "inv_first_by_rank": [4],
                        "inv_steady_by_rank": [2],
                    },
                },
            )
            rc_fsc, l_fsc = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_nd_first_scaling,
                base / "gates.json",
                cand_nd_first_scaling / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_fsc, 1, l_fsc)
            self.assertTrue(
                any("fwd_warmup=[2, 5]" in line for line in l_fsc),
                l_fsc,
            )

            cand_nd_verify_scaling = repo / "cand_nd_verify_scaling"
            write_declared_suite_run(
                repo,
                cand_nd_verify_scaling,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                gate_cell_overrides={
                    ck: {
                        "fwd_first_by_rank": [4],
                        "fwd_steady_by_rank": [2],
                        "post_fwd_inv_first_by_rank": [2],
                        "inv_first_by_rank": [4],
                        "inv_steady_by_rank": [2],
                    }
                    for ck in (nd32, nd64)
                },
                verify_alloc_overrides={nd32: 4, nd64: 8},
            )
            rc_vsc, l_vsc = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_nd_verify_scaling,
                base / "gates.json",
                cand_nd_verify_scaling / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_vsc, 1, l_vsc)
            self.assertTrue(
                any("local ND verify steady-state shape-scaling" in line for line in l_vsc),
                l_vsc,
            )

            cand_nd_byte_scaling = repo / "cand_nd_byte_scaling"
            write_declared_suite_run(
                repo,
                cand_nd_byte_scaling,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                gate_cell_overrides={
                    nd32: {
                        "fwd_first_by_rank": [1],
                        "fwd_steady_by_rank": [1],
                        "post_fwd_inv_first_by_rank": [1],
                        "inv_first_by_rank": [1],
                        "inv_steady_by_rank": [1],
                        "fwd_first_bytes_by_rank": [128],
                        "fwd_steady_bytes_by_rank": [128],
                        "post_fwd_inv_first_bytes_by_rank": [128],
                        "inv_first_bytes_by_rank": [128],
                        "inv_steady_bytes_by_rank": [128],
                    },
                    nd64: {
                        "fwd_first_by_rank": [1],
                        "fwd_steady_by_rank": [1],
                        "post_fwd_inv_first_by_rank": [1],
                        "inv_first_by_rank": [1],
                        "inv_steady_by_rank": [1],
                        "fwd_first_bytes_by_rank": [1024],
                        "fwd_steady_bytes_by_rank": [1024],
                        "post_fwd_inv_first_bytes_by_rank": [1024],
                        "inv_first_bytes_by_rank": [1024],
                        "inv_steady_bytes_by_rank": [1024],
                    },
                },
            )
            rc_bsc, l_bsc = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_nd_byte_scaling,
                base / "gates.json",
                cand_nd_byte_scaling / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_bsc, 1, l_bsc)
            self.assertTrue(
                any("fwd_steady_bytes=[128, 1024]" in line for line in l_bsc),
                l_bsc,
            )
            self.assertTrue(
                any("verify_steady_alloc_bytes=[256, 2048]" in line for line in l_bsc),
                l_bsc,
            )

            cand_nd_inv_masked = repo / "cand_nd_inv_masked"
            write_declared_suite_run(
                repo,
                cand_nd_inv_masked,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                gate_cell_overrides={
                    nd32: {
                        "fwd_first_by_rank": [1],
                        "fwd_steady_by_rank": [1],
                        "post_fwd_inv_first_by_rank": [1],
                        "post_fwd_inv_steady_by_rank": [1],
                        "inv_first_by_rank": [1],
                        "post_inv_fwd_first_by_rank": [1],
                        "inv_steady_by_rank": [1],
                        "post_inv_fwd_steady_by_rank": [1],
                        "fwd_first_bytes_by_rank": [256],
                        "fwd_steady_bytes_by_rank": [256],
                        "post_fwd_inv_first_bytes_by_rank": [2048],
                        "post_fwd_inv_steady_bytes_by_rank": [2048],
                        "inv_first_bytes_by_rank": [128],
                        "post_inv_fwd_first_bytes_by_rank": [256],
                        "inv_steady_bytes_by_rank": [128],
                        "post_inv_fwd_steady_bytes_by_rank": [256],
                    },
                    nd64: {
                        "fwd_first_by_rank": [1],
                        "fwd_steady_by_rank": [1],
                        "post_fwd_inv_first_by_rank": [1],
                        "post_fwd_inv_steady_by_rank": [1],
                        "inv_first_by_rank": [1],
                        "post_inv_fwd_first_by_rank": [1],
                        "inv_steady_by_rank": [1],
                        "post_inv_fwd_steady_by_rank": [1],
                        "fwd_first_bytes_by_rank": [256],
                        "fwd_steady_bytes_by_rank": [256],
                        "post_fwd_inv_first_bytes_by_rank": [2048],
                        "post_fwd_inv_steady_bytes_by_rank": [2048],
                        "inv_first_bytes_by_rank": [1024],
                        "post_inv_fwd_first_bytes_by_rank": [256],
                        "inv_steady_bytes_by_rank": [1024],
                        "post_inv_fwd_steady_bytes_by_rank": [256],
                    },
                },
            )
            rc_im, l_im = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_nd_inv_masked,
                base / "gates.json",
                cand_nd_inv_masked / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_im, 1, l_im)
            self.assertTrue(
                any("inv_steady_bytes=[128, 1024]" in line for line in l_im),
                l_im,
            )

            cand_nd_contradict = repo / "cand_nd_contradict"
            write_declared_suite_run(
                repo,
                cand_nd_contradict,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                gate_cell_overrides={
                    ck: {
                        "fwd_first_by_rank": [1],
                        "fwd_steady_by_rank": [1],
                        "fwd_first_bytes_by_rank": [0],
                        "fwd_steady_bytes_by_rank": [0],
                    }
                    for ck in (nd32, nd64)
                },
            )
            rc_ctr, l_ctr = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_nd_contradict,
                base / "gates.json",
                cand_nd_contradict / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_ctr, 1, l_ctr)
            self.assertTrue(
                any("contradictory call/byte counts" in line for line in l_ctr),
                l_ctr,
            )
            self.assertTrue(
                any("verify_inv_steady_alloc_bytes=[384, 1280]" in line for line in l_im),
                l_im,
            )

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

            cand_dist_inv_bytes = repo / "cand_dist_inv_bytes"
            write_declared_suite_run(
                repo,
                cand_dist_inv_bytes,
                "mini-dist",
                commit="b" * 40,
                elf_sha="c" * 64,
                gate_cell_overrides={
                    oop64: {
                        "inv_first_bytes_by_rank": [1024, 1024, 1024, 2048],
                        "inv_steady_bytes_by_rank": [1024, 1024, 1024, 2048],
                    },
                },
            )
            rc_dib, l_dib = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_dist_inv_bytes,
                base / "gates.json",
                cand_dist_inv_bytes / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_dib, 1, l_dib)
            self.assertTrue(
                any("distributed shape-scaling allocation regression" in line for line in l_dib),
                l_dib,
            )
            self.assertTrue(
                any("distributed total steady requested-byte increase" in line for line in l_dib),
                l_dib,
            )

            cand_dist_warmup_bytes = repo / "cand_dist_warmup_bytes"
            write_declared_suite_run(
                repo,
                cand_dist_warmup_bytes,
                "mini-dist",
                commit="b" * 40,
                elf_sha="c" * 64,
                gate_cell_overrides={
                    oop32: {
                        "inv_first_bytes_by_rank": [1024, 1280, 1024, 1024],
                    },
                },
            )
            rc_dwb, l_dwb = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_dist_warmup_bytes,
                base / "gates.json",
                cand_dist_warmup_bytes / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_dwb, 1, l_dwb)
            self.assertTrue(
                any("distributed inverse-first warmup allocation regression" in line for line in l_dwb),
                l_dwb,
            )

            cand_dist_whole_waived = repo / "cand_dist_whole_waived"
            write_declared_suite_run(
                repo,
                cand_dist_whole_waived,
                "mini-dist",
                commit="b" * 40,
                elf_sha="c" * 64,
                fftw_status="skipped",
            )
            rc_dww, l_dww = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_dist_whole_waived,
                base / "gates.json",
                cand_dist_whole_waived / "gates.json",
                allow_newly_skipped=[r"/fftw/"],
                repo_root=repo,
            )
            self.assertEqual(rc_dww, 0, l_dww)

            cand_dist_partial_shape = repo / "cand_dist_partial_shape"
            write_declared_suite_run(
                repo,
                cand_dist_partial_shape,
                "mini-dist",
                commit="b" * 40,
                elf_sha="c" * 64,
            )
            gd_part = json.loads((cand_dist_partial_shape / "gates.json").read_text(encoding="utf-8"))
            del gd_part["cells"][oop64]
            (cand_dist_partial_shape / "gates.json").write_text(
                json.dumps(gd_part), encoding="utf-8"
            )
            for csv_name in ("verify-dist-3d-4t.csv", "run0-dist-3d-4t.csv", "run1-dist-3d-4t.csv"):
                with (cand_dist_partial_shape / csv_name).open(encoding="utf-8") as h_in:
                    rows = list(csv.DictReader(h_in))
                with (cand_dist_partial_shape / csv_name).open("w", newline="", encoding="utf-8") as h:
                    w = csv.DictWriter(h, fieldnames=CSV_COLUMNS)
                    w.writeheader()
                    for r in rows:
                        if (
                            r["family"] == "dist_c2c_p2p"
                            and r["row"] == "rustfft"
                            and r["m"] == "64"
                        ):
                            r["status"] = "skipped"
                            r["note"] = "waived"
                            r["total_ms"] = ""
                            r["per_item_us"] = ""
                            r["samples_ms"] = ""
                        w.writerow(r)
            rc_dps, l_dps = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_dist_partial_shape,
                base / "gates.json",
                cand_dist_partial_shape / "gates.json",
                allow_newly_skipped=[r"dist_c2c_p2p/f64//64"],
                repo_root=repo,
            )
            self.assertEqual(rc_dps, 1, l_dps)
            self.assertTrue(
                any("partially active multi-shape group" in line for line in l_dps),
                l_dps,
            )

    def test_e0_fft_calibration_preserves_setup_peak_and_uses_trusted_bytes(self) -> None:
        key = "dist-len1/dist_c2r_p2p/f32//1/24/24/1/fftw/1"
        baseline = {"library": {"commit": T0_SHA}}
        head = "b" * 40
        candidate = {
            "library": {"commit": head}, "suite_id": "pencil-distributed",
            "target_profile": "example", "host": {"hostname": "example"},
            "suite_sha256": "d" * 64,
        }
        build = {name: name for name in CHECKER.E0_FFT_BUILD_FIELDS}
        old = {"max_rank_peak_live_bytes": 100}
        rank = {
            "constructor_peak_bytes": 10, "constructor_retained_bytes": 10,
            "after_constructor_peak_bytes": 134, "before_plan_ready_peak_bytes": 108,
            "fftw_install_retained_bytes": 4,
        }
        new = {
            "max_rank_peak_live_bytes": 134,
            "cpu_engine_peak_windows": {"forward_first": [rank], "inverse_first": [dict(rank)]},
        }
        owners = [[[6, 26, 4]], [[6, 26, 4]]]
        data = {
            "identity": {
                "t0_commit": T0_SHA, "candidate_commit": head, "target_profile": "example",
                "hostname": "example", "suite_sha256": "d" * 64, "build": build,
            },
            "cells": {key: {
                "t0": CHECKER.gate_memory_fingerprint(old),
                "candidate": CHECKER.gate_memory_fingerprint(new), "windows": owners,
            }},
        }
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp)
            subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
            cargo = repo / "Cargo.toml"
            cargo.write_text("[workspace]\n", encoding="utf-8")
            commit = ["git", "-c", "user.email=test@example.invalid", "-c", "user.name=Test", "commit", "-qm"]
            subprocess.run(["git", "add", "Cargo.toml"], cwd=repo, check=True)
            subprocess.run([*commit, "measurement sources"], cwd=repo, check=True)
            harness = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
            data["harness_measurement_sha256"] = CHECKER.harness_measurement_fingerprint(repo, harness)
            candidate["harness"] = {"commit": harness}
            raw = json.dumps(data).encode()
            policy = {"candidate_commit": head, "sha256": hashlib.sha256(raw).hexdigest()}
            file = repo / CHECKER.E0_FFT_CALIBRATION_PATH
            file.parent.mkdir()
            file.write_bytes(raw)

            def evaluate(ref=None):
                return CHECKER.e0_fft_calibrated_peaks(
                    policy, repo, ref, baseline, candidate, build, {key: old}, {key: new},
                )

            self.assertEqual(evaluate(), {key: 100})
            cfg = yaml.safe_load(GATES_YAML.read_text(encoding="utf-8"))
            cfg["thresholds"]["e0_fft_memory_calibration"] = policy
            CHECKER.validate_gates_config(cfg, file)
            subprocess.run(["git", "add", str(file)], cwd=repo, check=True)
            subprocess.run([*commit, "predeclare measurement calibration"], cwd=repo, check=True)
            file.write_bytes(b"{}")
            with_calibration = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
            candidate["harness"]["commit"] = with_calibration
            self.assertEqual(evaluate("main"), {key: 100})
            cargo.write_text("[workspace]\nmembers = []\n", encoding="utf-8")
            subprocess.run(["git", "add", "Cargo.toml"], cwd=repo, check=True)
            subprocess.run([*commit, "change measurement sources"], cwd=repo, check=True)
            candidate["harness"]["commit"] = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repo, text=True,
            ).strip()
            with self.assertRaisesRegex(ValueError, "different measurement sources"):
                evaluate("main")
            candidate["harness"]["commit"] = with_calibration
            with self.assertRaisesRegex(ValueError, "calibration digest mismatch"):
                evaluate()
            candidate["library"]["commit"] = "e" * 40
            self.assertEqual(evaluate("main"), {})
            candidate["library"]["commit"] = head
            old["max_rank_peak_live_bytes"] += 1
            with self.assertRaisesRegex(ValueError, "fields differ from the E0 FFT calibration"):
                evaluate("main")

        late = dict(rank, after_constructor_peak_bytes=146, before_plan_ready_peak_bytes=124)
        self.assertEqual(CHECKER.calibrated_fft_peak_bytes(key, [[rank], [late]], owners, 100), 114)
        self.assertEqual(CHECKER.calibrated_fft_peak_bytes(key, [[rank], [rank]], [owners[0], [[6, 10, 4]]], 100), 116)
        with self.assertRaisesRegex(ValueError, "wrong rank count"):
            CHECKER.calibrated_fft_peak_bytes(key, [[rank]], [owners[0] * 2], 100)
        with self.assertRaisesRegex(ValueError, "does not fit the measured setup"):
            CHECKER.calibrated_fft_peak_bytes(key, [[rank]], [[[6, 26, 5]]], 100)

    def test_e2_peak_accounting_requires_matching_binary_and_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp)
            policy = setup_mini_repo(repo)
            base = repo / "base"
            write_declared_suite_run(repo, base, "mini-local")
            packages = ("tenferro-fft", "tenferro-cpu", "tenferro-tensor")
            for case in ("e2", "stale-lock", "wrong-api", "missing-window", "over-limit"):
                with self.subTest(case=case):
                    cand = repo / case
                    names = (*packages, "pencil-fftw") if case == "stale-lock" else packages
                    lock = "".join(f'[[package]]\nname = "{p}"\n' for p in names).encode()
                    write_declared_suite_run(
                        repo, cand, "mini-local", commit="b" * 40, elf_sha="c" * 64,
                        lock_content=lock, paired_t0_dir=base,
                    )
                    path = cand / "gates.json"
                    gates = json.loads(path.read_text())
                    gates["build_measured_api"] = "tenferro-e2"
                    for key, cell in gates["cells"].items():
                        if case == "missing-window" and "/c2c_1d/" in key:
                            continue
                        peak = 522_000 if case == "over-limit" and "/c2c_1d/" in key else 520_000
                        cell["max_rank_peak_live_bytes"] = peak
                        rank = dict(constructor_peak_bytes=12_000, constructor_retained_bytes=11_696,
                                    after_constructor_peak_bytes=peak, before_plan_ready_peak_bytes=400_000,
                                    fftw_install_retained_bytes=336 if "/fftw/" in key else 0)
                        cell["cpu_engine_peak_windows"] = dict(forward_first=[rank], inverse_first=[rank])
                    path.write_text(json.dumps(gates))
                    with (cand / "binary-info.txt").open("a") as f:
                        api = "tenferro" if case == "wrong-api" else "tenferro-e2"
                        f.write(f"build.measured_api={api}\n")
                    rc, lines = CHECKER.evaluate(
                        policy, base, cand, base / "gates.json", path, repo_root=repo,
                    )
                    if case == "e2":
                        self.assertEqual(rc, 0, lines)
                    else:
                        self.assertEqual(rc, 1, lines)
                        reason = {"stale-lock": "resolved lock", "wrong-api": "build.measured_api",
                                  "missing-window": "missing E2", "over-limit": "peak live-byte regression"}
                        self.assertIn(reason[case], "\n".join(lines))

    def test_e2_engine_windows_are_required_only_for_measured_fft_plans(self) -> None:
        rank = {
            "constructor_peak_bytes": 20,
            "constructor_retained_bytes": 10,
            "after_constructor_peak_bytes": 120,
            "before_plan_ready_peak_bytes": 90,
            "fftw_install_retained_bytes": 4,
        }

        def parse(family, windows, *, e2=True, t0=False, peak=120):
            local = not family.startswith("dist_")
            regime = "local-1d" if local else "dist-3d"
            return CHECKER.parse_cpu_engine_peak_windows(
                f"{regime}/{family}/f32//32/32/32/1/fftw/1", windows, 1, family, local,
                is_t0_commit=t0, is_e2=e2, raw_peak_bytes=peak,
            )

        both = {"forward_first": [rank], "inverse_first": [rank]}
        for family in ("c2c_1d", "r2c_1d", "c2r_1d", "r2r_dct2", "r2r_dst4", "dht_1d",
                       "dist_r2r_dct2_p2p", "dist_dht_a2a", "dist_dht_inplace_p2p"):
            with self.subTest(family=family):
                windows = both if "_inplace_" not in family else dict(both, inverse_first=None)
                parsed = parse(family, windows)
                self.assertEqual(CHECKER.cpu_engine_adjusted_peak_bytes(parsed), 110)
                self.assertNotIn(family, CHECKER.E0_ENGINE_PEAK_FAMILIES)
                with self.assertRaisesRegex(ValueError, "family set"):
                    parse(family, windows, e2=False)
                with self.assertRaisesRegex(ValueError, "T0 cells"):
                    parse(family, windows, t0=True)
                with self.assertRaisesRegex(ValueError, "missing.*windows"):
                    parse(family, None)
                with self.assertRaisesRegex(ValueError, "recorded peak"):
                    parse(family, windows, peak=121)
        for family in ("local_transpose", "dist_mixed_r2c_r2r_p2p", "r2r_dct9"):
            with self.assertRaisesRegex(ValueError, "family set"):
                parse(family, both)
        legacy = {k: rank[k] for k in CHECKER.CPU_ENGINE_PEAK_FIELDS}
        with self.assertRaisesRegex(ValueError, "schema"):
            parse("dht_1d", {"forward_first": [legacy], "inverse_first": [legacy]})

    def test_empty_cpu_engine_peak_split_raw_and_adjusted_scope(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp)
            gates_yaml = setup_mini_repo(repo)
            nd32 = "local-3d/c2c_nd_inplace/f64//32/32/32/1/rustfft/1"
            oop = "dist-3d/dist_c2c_p2p/f64//32/32/32/1/rustfft/4"
            ip = "dist-3d/dist_c2c_inplace_p2p/f64//32/32/32/1/rustfft/4"

            def windows(fwd, inv=None):
                return {"forward_first": fwd, "inverse_first": inv}

            def rank(ctor_peak, retained, after):
                return {
                    "constructor_peak_bytes": ctor_peak,
                    "constructor_retained_bytes": retained,
                    "after_constructor_peak_bytes": after,
                }

            base = repo / "base"
            write_declared_suite_run(repo, base, "mini-local", peak_bytes=500_000)
            base_dist = repo / "base_dist"
            write_declared_suite_run(repo, base_dist, "mini-dist", peak_bytes=500_000)

            # The raw peak exceeds T0 by 4%. Both windows retain an empty engine.
            cand = repo / "cand"
            cand_raw = 520_000
            write_declared_suite_run(
                repo,
                cand,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                peak_bytes=500_000,
                gate_cell_overrides={
                    nd32: {
                        "max_rank_peak_live_bytes": cand_raw,
                        "cpu_engine_peak_windows": windows(
                            [rank(20_500, 11_696, cand_raw)],
                            [rank(11_696, 11_696, 500_000)],
                        ),
                    }
                },
            )
            rc_raw, l_raw = CHECKER.evaluate(
                gates_yaml,
                base,
                cand,
                base / "gates.json",
                cand / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_raw, 0, l_raw)

            # The trusted flag off keeps the raw 1.02 comparison, so the same bytes fail.
            flag_off = yaml.safe_load(gates_yaml.read_text(encoding="utf-8"))
            flag_off["thresholds"]["exclude_empty_cpu_engine_live_bytes"] = False
            gates_yaml_off = repo / "t0-gates-flag-off.yaml"
            gates_yaml_off.write_text(yaml.safe_dump(flag_off, sort_keys=False), encoding="utf-8")
            rc_off, l_off = CHECKER.evaluate(
                gates_yaml_off,
                base,
                cand,
                base / "gates.json",
                cand / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_off, 1, l_off)
            self.assertTrue(any("peak live-byte regression" in line for line in l_off), l_off)
            self.assertTrue(
                any(f"[raw candidate {cand_raw} B" in line for line in l_off), l_off
            )

            # The constructor gives the raw maximum, but 540,000 - 11,696 B still
            # exceeds the 510,000 B adjusted limit.
            cand_ctor_dominant = repo / "cand_ctor_dominant"
            write_declared_suite_run(
                repo,
                cand_ctor_dominant,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                peak_bytes=500_000,
                gate_cell_overrides={
                    nd32: {
                        "max_rank_peak_live_bytes": 560_000,
                        "cpu_engine_peak_windows": windows(
                            [rank(560_000, 11_696, 540_000)],
                            [rank(11_696, 11_696, 500_000)],
                        ),
                    }
                },
            )
            rc_ctor, l_ctor = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_ctor_dominant,
                base / "gates.json",
                cand_ctor_dominant / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_ctor, 1, l_ctor)
            self.assertTrue(any("peak live-byte regression" in line for line in l_ctor), l_ctor)

            # Every consistency rule of the split is enforced.
            reject_number = 0

            def expect_reject(overrides, needle: str) -> None:
                nonlocal reject_number
                reject_number += 1
                run = repo / f"reject-{reject_number}"
                write_declared_suite_run(
                    repo,
                    run,
                    "mini-local",
                    commit="b" * 40,
                    elf_sha="c" * 64,
                    peak_bytes=500_000,
                    gate_cell_overrides={
                        nd32: {"max_rank_peak_live_bytes": 520_000, **overrides}
                    },
                )
                rc, lines = CHECKER.evaluate(
                    gates_yaml,
                    base,
                    run,
                    base / "gates.json",
                    run / "gates.json",
                    repo_root=repo,
                )
                self.assertEqual(rc, 1, lines)
                self.assertTrue(any(needle in line for line in lines), (needle, lines))

            def both(first):
                return windows(first, list(first))

            expect_reject(
                {"cpu_engine_peak_windows": both([rank(520_000, 520_001, 520_000)])},
                "retains 520001 B above its constructor peak",
            )
            expect_reject(
                {"cpu_engine_peak_windows": both([rank(520_000, 11_696, 11_696)])},
                "does not exceed the retained",
            )
            expect_reject(
                {"cpu_engine_peak_windows": both([rank(20_000, 11_696, 500_000)])},
                "does not equal the recorded peak",
            )
            expect_reject(
                {"cpu_engine_peak_windows": windows([rank(520_000, 11_696, 520_000)], [])},
                "must be a list of length 1",
            )
            expect_reject(
                {"cpu_engine_peak_windows": both([rank(True, 11_696, 520_000)])},
                "must be a non-negative integer",
            )
            expect_reject(
                {"cpu_engine_peak_windows": {"forward_first": [rank(520_000, 11_696, 520_000)]}},
                "must be a mapping of exactly",
            )

            ready = dict(rank(20_000, 11_696, 520_000), before_plan_ready_peak_bytes=21_000)
            expect_reject(
                {"cpu_engine_peak_windows": both([ready])},
                "invalid or mixed cpu_engine_peak_windows schema",
            )
            for overrides in (
                {"before_plan_ready_peak_bytes": 520_001, "fftw_install_retained_bytes": 0},
                {"before_plan_ready_peak_bytes": 11_695, "fftw_install_retained_bytes": 0},
                {"fftw_install_retained_bytes": 1},
            ):
                expect_reject(
                    {"cpu_engine_peak_windows": both([ready | overrides])},
                    "invalid FFT setup split",
                )

            # A one-window in-place cell must not claim an inverse-first window, and a
            # family outside the declared set may not carry the field at all.
            cand_ip = repo / "cand_ip"
            write_declared_suite_run(
                repo,
                cand_ip,
                "mini-dist",
                commit="b" * 40,
                elf_sha="c" * 64,
                peak_bytes=500_000,
                paired_t0_dir=base_dist,
                gate_cell_overrides={
                    ip: {
                        "max_rank_peak_live_bytes": 520_000,
                        "cpu_engine_peak_windows": windows(
                            [rank(520_000, 11_696, 520_000)] * 4
                        ),
                    }
                },
            )
            rc_ip_ok, l_ip_ok = CHECKER.evaluate(
                gates_yaml,
                base_dist,
                cand_ip,
                base_dist / "gates.json",
                cand_ip / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_ip_ok, 0, l_ip_ok)

            cand_ip_bad = repo / "cand_ip_bad"
            write_declared_suite_run(
                repo,
                cand_ip_bad,
                "mini-dist",
                commit="b" * 40,
                elf_sha="c" * 64,
                peak_bytes=500_000,
                paired_t0_dir=base_dist,
                gate_cell_overrides={
                    ip: {
                        "max_rank_peak_live_bytes": 520_000,
                        "cpu_engine_peak_windows": windows(
                            [rank(520_000, 11_696, 520_000)] * 4,
                            [rank(520_000, 11_696, 520_000)] * 4,
                        ),
                    }
                },
            )
            rc_ip_bad, l_ip_bad = CHECKER.evaluate(
                gates_yaml,
                base_dist,
                cand_ip_bad,
                base_dist / "gates.json",
                cand_ip_bad / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_ip_bad, 1, l_ip_bad)
            self.assertTrue(
                any("inverse_first must be null" in line for line in l_ip_bad), l_ip_bad
            )

            # A family outside the declared set may not carry the split at all, even when the
            # split itself is consistent.
            off_set = "local-1d/c2c_1d/f64//63/63//1/rustfft/1"
            cand_off_set = repo / "cand_off_set"
            write_declared_suite_run(
                repo,
                cand_off_set,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                peak_bytes=500_000,
                gate_cell_overrides={
                    off_set: {
                        "max_rank_peak_live_bytes": 520_000,
                        "cpu_engine_peak_windows": windows(
                            [rank(520_000, 11_696, 520_000)],
                            [rank(520_000, 11_696, 520_000)],
                        ),
                    }
                },
            )
            rc_off_set, l_off_set = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_off_set,
                base / "gates.json",
                cand_off_set / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_off_set, 1, l_off_set)
            self.assertTrue(
                any("is not in the declared cpu_engine_peak_windows family set" in line for line in l_off_set),
                l_off_set,
            )

            # A T0 baseline may never carry the split.
            base_split = repo / "base_split"
            write_declared_suite_run(
                repo,
                base_split,
                "mini-local",
                peak_bytes=500_000,
                gate_cell_overrides={
                    nd32: {
                        "max_rank_peak_live_bytes": 500_000,
                        "cpu_engine_peak_windows": windows([rank(500_000, 11_696, 500_000)]),
                    }
                },
            )
            rc_t0, l_t0 = CHECKER.evaluate(
                gates_yaml,
                base_split,
                base_split,
                base_split / "gates.json",
                base_split / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_t0, 1, l_t0)
            self.assertTrue(
                any("T0 cells must not declare cpu_engine_peak_windows" in line for line in l_t0),
                l_t0,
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

            rc_str_waiver, l_str_waiver = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_skip,
                base / "gates.json",
                cand_skip / "gates.json",
                allow_newly_skipped="/fftw/",  # type: ignore[arg-type]
                repo_root=repo,
            )
            self.assertEqual(rc_str_waiver, 1, l_str_waiver)
            self.assertTrue(
                any("must be a list of regex strings" in line for line in l_str_waiver),
                l_str_waiver,
            )

            cand_bad_waiver = (
                repo / "data" / "results" / "xeon6226r-cpu" / "mini-local" / "20261207T020000Z"
            )
            write_declared_suite_run(
                repo,
                cand_bad_waiver,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                fftw_status="skipped",
                rustfft_samples_run0=[0.100, 0.100, 0.101, 0.099, 0.100, 0.100, 0.101],
                rustfft_samples_run1=[0.100, 0.101, 0.100, 0.099, 0.100, 0.100, 0.101],
            )
            (cand_bad_waiver / "gate_waivers.yaml").write_text(
                "allow_newly_skipped: /fftw/\n", encoding="utf-8"
            )
            self.assertEqual(PUBLISHER.enforce_t0_gates(repo, [str(cand_bad_waiver)]), 1)
            self.assertEqual(
                CHECKER.main(
                    [
                        "--gates",
                        str(gates_yaml),
                        "--baseline-run",
                        str(base),
                        "--candidate-run",
                        str(cand_bad_waiver),
                    ]
                ),
                1,
            )

            self.assertEqual(
                CHECKER.main(
                    [
                        "--gates",
                        str(repo / "missing-gates.yaml"),
                        "--baseline-run",
                        str(base),
                    ]
                ),
                1,
            )
            rc_bad_regex, l_bad_regex = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_skip,
                base / "gates.json",
                cand_skip / "gates.json",
                allow_newly_skipped=["[unclosed"],
                repo_root=repo,
            )
            self.assertEqual(rc_bad_regex, 1, l_bad_regex)
            self.assertTrue(
                any("invalid allow_newly_skipped regex" in line for line in l_bad_regex),
                l_bad_regex,
            )

            cand_gates_turbo_on = repo / "cand_gates_turbo_on"
            write_declared_suite_run(
                repo,
                cand_gates_turbo_on,
                "mini-local",
                gates_host_overrides={"power": {"intel_no_turbo": "0"}},
            )
            rc_gto, l_gto = CHECKER.evaluate(
                gates_yaml,
                cand_gates_turbo_on,
                cand_gates_turbo_on,
                cand_gates_turbo_on / "gates.json",
                cand_gates_turbo_on / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_gto, 1, l_gto)
            self.assertTrue(any("turbo/boost was enabled" in line for line in l_gto), l_gto)

            cand_gates_host_drift = repo / "cand_gates_host_drift"
            write_declared_suite_run(
                repo,
                cand_gates_host_drift,
                "mini-local",
                gates_host_overrides={"hostname": "different-host"},
            )
            rc_ghd, l_ghd = CHECKER.evaluate(
                gates_yaml,
                cand_gates_host_drift,
                cand_gates_host_drift,
                cand_gates_host_drift / "gates.json",
                cand_gates_host_drift / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_ghd, 1, l_ghd)
            self.assertTrue(any("gates.json host.hostname" in line for line in l_ghd), l_ghd)

            cand_numa_bal_drift = repo / "cand_numa_bal_drift"
            write_declared_suite_run(
                repo,
                cand_numa_bal_drift,
                "mini-local",
                gates_host_overrides={
                    "numa": {"nodes": 2, "cpulists": {"0": "0-15", "1": "16-31"}, "balancing": "0"}
                },
            )
            rc_nbd, l_nbd = CHECKER.evaluate(
                gates_yaml,
                cand_numa_bal_drift,
                cand_numa_bal_drift,
                cand_numa_bal_drift / "gates.json",
                cand_numa_bal_drift / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_nbd, 1, l_nbd)
            self.assertTrue(any("gates.json host.numa" in line for line in l_nbd), l_nbd)

            for bad_age_val in ("null", ".nan", "-1", "'abc'"):
                bad_gates_yaml = repo / "bad-age-gates.yaml"
                bad_cfg = yaml.safe_load(gates_yaml.read_text(encoding="utf-8"))
                bad_gates_yaml.write_text(
                    yaml.safe_dump(bad_cfg, sort_keys=False)
                    + f"\nthresholds_override_unused: true\n",
                    encoding="utf-8",
                )
                raw_txt = gates_yaml.read_text(encoding="utf-8").replace(
                    "max_paired_baseline_age_hours: 72",
                    f"max_paired_baseline_age_hours: {bad_age_val}",
                )
                bad_gates_yaml.write_text(raw_txt, encoding="utf-8")
                rc_ba, l_ba = CHECKER.evaluate(
                    bad_gates_yaml,
                    base,
                    cand_skip,
                    base / "gates.json",
                    cand_skip / "gates.json",
                    allow_newly_skipped=[r"/fftw/"],
                    repo_root=repo,
                )
                self.assertEqual(rc_ba, 1, (bad_age_val, l_ba))
                self.assertTrue(
                    any("max_paired_baseline_age_hours" in line for line in l_ba),
                    (bad_age_val, l_ba),
                )

            for null_list_key in ("tiny_edge_regimes", "local_nd_candidate_families"):
                null_list_yaml = repo / f"null-{null_list_key}.yaml"
                null_cfg = yaml.safe_load(gates_yaml.read_text(encoding="utf-8"))
                null_cfg["thresholds"][null_list_key] = None
                null_list_yaml.write_text(
                    yaml.safe_dump(null_cfg, sort_keys=False), encoding="utf-8"
                )
                rc_nl, l_nl = CHECKER.evaluate(
                    null_list_yaml,
                    base,
                    base,
                    base / "gates.json",
                    base / "gates.json",
                    repo_root=repo,
                )
                self.assertEqual(rc_nl, 1, (null_list_key, l_nl))
                self.assertTrue(
                    any(null_list_key in line for line in l_nl), (null_list_key, l_nl)
                )

            swapped_csv_run = repo / "swapped_csv_run"
            write_declared_suite_run(repo, swapped_csv_run, "mini-local")
            b1d = (swapped_csv_run / "run0-local-1d-1t.csv").read_text(encoding="utf-8")
            b3d = (swapped_csv_run / "run0-local-3d-1t.csv").read_text(encoding="utf-8")
            (swapped_csv_run / "run0-local-1d-1t.csv").write_text(b3d, encoding="utf-8")
            (swapped_csv_run / "run0-local-3d-1t.csv").write_text(b1d, encoding="utf-8")
            rc_swp, l_swp = CHECKER.evaluate(
                gates_yaml,
                swapped_csv_run,
                swapped_csv_run,
                swapped_csv_run / "gates.json",
                swapped_csv_run / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_swp, 1, l_swp)
            self.assertTrue(any("does not match filename" in line for line in l_swp), l_swp)

            swapped_thr_dist = repo / "swapped_thr_dist"
            shutil.copyfile(
                REPO_ROOT / "benchmarks" / "suites" / "pencil-distributed.yaml",
                repo / "benchmarks" / "suites" / "pencil-distributed.yaml",
            )
            write_declared_suite_run(repo, swapped_thr_dist, "pencil-distributed")
            b4 = (swapped_thr_dist / "run0-dist-3d-4t.csv").read_text(encoding="utf-8")
            b6 = (swapped_thr_dist / "run0-dist-3d-6t.csv").read_text(encoding="utf-8")
            (swapped_thr_dist / "run0-dist-3d-4t.csv").write_text(b6, encoding="utf-8")
            (swapped_thr_dist / "run0-dist-3d-6t.csv").write_text(b4, encoding="utf-8")
            rc_swp_t, l_swp_t = CHECKER.evaluate(
                gates_yaml,
                swapped_thr_dist,
                swapped_thr_dist,
                swapped_thr_dist / "gates.json",
                swapped_thr_dist / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_swp_t, 1, l_swp_t)
            self.assertTrue(any("does not match filename" in line for line in l_swp_t), l_swp_t)

            from campaign_toolkit import hostinfo

            live_gate_host = RECORDER.collect_live_host_state("/")
            tk_host = hostinfo.collect("/")
            for k in ("cpu", "logical_cpus", "power", "numa"):
                self.assertEqual(live_gate_host[k], tk_host[k])

    def test_end_to_end_report_publish_and_check_generated_on_full_184_cell_local_suite(self) -> None:
        import subprocess

        extern_src = REPO_ROOT / "extern" / "pencil-rs"
        self.assertTrue((extern_src / ".git").exists(), f"missing {extern_src}")

        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp) / "campaign-copy"
            repo.mkdir(parents=True, exist_ok=True)
            for rel_dir in ("benchmarks", "scripts", "pins"):
                shutil.copytree(REPO_ROOT / rel_dir, repo / rel_dir)
            (repo / "result").mkdir(parents=True, exist_ok=True)
            (repo / "extern").mkdir(parents=True, exist_ok=True)
            (repo / "extern" / "pencil-rs").symlink_to(extern_src)

            subprocess.run(["git", "-C", str(repo), "init", "-q", "-b", "main"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "ci@example.com"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "CI"], check=True)
            self.assertEqual(gen_index.main(["--write"], root=repo), 0)
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)

            run_dir = (
                repo / "data" / "results" / "xeon6226r-cpu" / "pencil-local" / "20261207T000000Z"
            )
            write_eight_set_local_run(repo, run_dir)

            gdata = json.loads((run_dir / "gates.json").read_text(encoding="utf-8"))
            self.assertEqual(len(gdata["cells"]), 176)
            ok_verify = 0
            skipped_verify = 0
            for vpath in sorted(run_dir.glob("verify-*.csv")):
                with vpath.open(encoding="utf-8") as h_v:
                    for row in csv.DictReader(h_v):
                        if row["status"] == "ok":
                            ok_verify += 1
                        elif row["status"] == "skipped":
                            skipped_verify += 1
            self.assertEqual(ok_verify, 176)
            self.assertEqual(skipped_verify, 8)

            self.assertEqual(validate_run.main([str(run_dir / "run.yaml")], root=repo), 0)
            self.assertEqual(report_run.main(["--run-dir", str(run_dir)], root=repo), 0)
            self.assertTrue((run_dir / "report.md").is_file())
            self.assertEqual(PUBLISHER.main([str(run_dir)], root=repo), 0)
            self.assertEqual(check_generated.main(["--all"], root=repo), 0)
            pages = check_generated.record_pages(repo / "result")
            self.assertEqual(len(pages), 1)

    def test_record_gates_end_to_end_on_non_t0_candidate_before_launcher_archived(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp) / "e2e-cand-gates"
            gates_yaml = setup_mini_repo(repo)
            (repo / "scripts").mkdir(parents=True, exist_ok=True)
            for sname in ("check_t0_gates.py", "record_gates.py", "pin_active_t0.py"):
                shutil.copyfile(REPO_ROOT / "scripts" / sname, repo / "scripts" / sname)
            (repo / "benchmarks" / "scripts").mkdir(parents=True, exist_ok=True)
            mock_pinned = repo / "benchmarks" / "scripts" / "pinned.sh"
            mock_pinned.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                'cset="$1"; shift\n'
                '[[ "${1:-}" == "--" ]] && shift\n'
                'echo "pinned.sh: cpus=${cset} idle_window=3s max_busy=0.05 retries=3" >&2\n'
                '"$@"\n'
                'echo "pinned.sh: cpus ${cset} idle before and after (attempt 1)" >&2\n',
                encoding="utf-8",
            )
            mock_pinned.chmod(0o755)

            sdir = repo / "data" / "results" / "xeon6226r-cpu" / "mini-local"
            t0_dir = sdir / "20261207T000000Z"
            cand_dir = sdir / "20261207T010000Z"
            write_declared_suite_run(
                repo, t0_dir, "mini-local", timestamp="2026-12-07T00:00:00Z"
            )
            self.assertEqual(PINNER.main([str(t0_dir), "--gates", str(gates_yaml)]), 0)
            write_declared_suite_run(
                repo,
                cand_dir,
                "mini-local",
                commit="b" * 40,
                timestamp="2026-12-07T01:00:00Z",
                paired_t0_dir=t0_dir,
            )

            ref_gates = json.loads((cand_dir / "gates.json").read_text(encoding="utf-8"))
            # (E0) record_gates.py must carry the empty-CpuEngine peak split through unchanged.
            split_cell = "local-3d/c2c_nd_inplace/f64//32/32/32/1/rustfft/1"
            split_peak = ref_gates["cells"][split_cell]["max_rank_peak_live_bytes"]
            ref_gates["cells"][split_cell]["cpu_engine_peak_windows"] = {
                "forward_first": [
                    {
                        "constructor_peak_bytes": 11_696,
                        "constructor_retained_bytes": 11_696,
                        "after_constructor_peak_bytes": split_peak,
                    }
                ],
                "inverse_first": [
                    {
                        "constructor_peak_bytes": 11_696,
                        "constructor_retained_bytes": 11_696,
                        "after_constructor_peak_bytes": split_peak,
                    }
                ],
            }
            ext_bin = repo / "ext-target-bin"
            ext_bin.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cand_dir / "Cargo.lock.resolved", ext_bin / "Cargo.lock.resolved")
            lock_sha = hashlib.sha256((ext_bin / "Cargo.lock.resolved").read_bytes()).hexdigest()

            fake_pbench = ext_bin / "pbench"
            fake_pbench.write_text(
                "#!/usr/bin/env python3\n"
                "import json, pathlib, sys\n"
                "sub = sys.argv[1]\n"
                "if sub == 'info':\n"
                f"    print('vendor.name=none')\n"
                f"    print('vendor.linkage=none')\n"
                f"    print('fftw.available=true')\n"
                f"    print('fftw.f64_version=fftw-3.3.10')\n"
                f"    print('fftw.f64_sha256={'2' * 64}')\n"
                f"    print('fftw.f32_version=fftw-3.3.10-sse2-avx')\n"
                f"    print('fftw.f32_sha256={'3' * 64}')\n"
                f"    print('mpi.library_version=Open MPI v4.1.6 (synthetic)')\n"
                f"    print('mpi.library_sha256={'1' * 64}')\n"
                f"    print('pencil.commit={'b' * 40}')\n"
                f"    print('pencil.dirty=false')\n"
                f"    print('build.profile=release')\n"
                f"    print('build.rustc=rustc 1.96.0 (synthetic)')\n"
                f"    print('build.codegen_sha256={'9' * 64}')\n"
                "elif sub == 'gates':\n"
                "    args = sys.argv[2:]\n"
                "    reg = args[args.index('--regime') + 1]\n"
                "    out = pathlib.Path(args[args.index('--out') + 1])\n"
                f"    all_cells = json.loads({json.dumps(json.dumps(ref_gates['cells']))})\n"
                "    sub_cells = {k: v for k, v in all_cells.items() if k.startswith(reg + '/')}\n"
                "    out.write_text(json.dumps({'observed_cpus': '16', 'cells': sub_cells}))\n",
                encoding="utf-8",
            )
            fake_pbench.chmod(0o755)
            real_elf_sha = hashlib.sha256(fake_pbench.read_bytes()).hexdigest()
            t0_ev_sha = CHECKER.compute_t0_evidence_sha256(t0_dir)
            ext_launcher = ext_bin / "pbench-launch"
            ext_launcher.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                'HERE="$(cd "$(dirname "$0")" && pwd)"\n'
                f'EXPECTED_ELF_SHA="{real_elf_sha}"\n'
                f'EXPECTED_LOCK_SHA="{lock_sha}"\n'
                f'EXPECTED_T0_RUN="{t0_dir.name}"\n'
                f'EXPECTED_T0_EVIDENCE_SHA="{t0_ev_sha}"\n'
                'sub="${1:-}"\n'
                'if [[ "$sub" == "info" ]]; then\n'
                '    "$HERE/pbench" "$@"\n'
                '    printf "t0.baseline_run=%s\\nt0.baseline_evidence_sha256=%s\\n" "$EXPECTED_T0_RUN" "$EXPECTED_T0_EVIDENCE_SHA"\n'
                "    exit 0\n"
                "fi\n"
                'exec "$HERE/pbench" "$@"\n',
                encoding="utf-8",
            )
            ext_launcher.chmod(0o755)
            ext_launcher_sha = hashlib.sha256(ext_launcher.read_bytes()).hexdigest()

            cand_manifest = yaml.safe_load((cand_dir / "run.yaml").read_text(encoding="utf-8"))
            cand_manifest["binary"] = {"path": str(ext_launcher), "sha256": ext_launcher_sha}
            (cand_dir / "run.yaml").write_text(
                yaml.safe_dump(cand_manifest, sort_keys=False), encoding="utf-8"
            )
            ledger_path = sdir / CHECKER.PREMEASUREMENT_LEDGER_FILENAME
            updated_rows = []
            for line in ledger_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj.get("phase") == "completed" and obj.get("candidate_run") == cand_dir.name:
                    obj["binary_sha256"] = ext_launcher_sha
                updated_rows.append(json.dumps(obj, sort_keys=True))
            ledger_path.write_text("\n".join(updated_rows) + "\n", encoding="utf-8")

            for to_remove in (
                cand_dir / "gates.json",
                cand_dir / "pbench-launch",
                cand_dir / "Cargo.lock.resolved",
                cand_dir / "suite.yaml",
                *cand_dir.glob("gates-*.guard"),
            ):
                to_remove.unlink()
            self.assertFalse((cand_dir / "pbench-launch").exists())
            self.assertFalse((cand_dir / "gates.json").exists())

            cand_pols = json.loads((cand_dir / "cpu-policies.json").read_text(encoding="utf-8"))
            fixed_lock = RECORDER.fixed_gate_lock_path(repo, cand_dir.resolve())
            held_fd = RECORDER.acquire_gate_lock(fixed_lock, None)
            try:
                with self.assertRaises(SystemExit) as lock_exc:
                    RECORDER.main(
                        [
                            "mini-local",
                            "--binary",
                            str(ext_launcher),
                            "--run-dir",
                            str(cand_dir),
                        ],
                        root_override=repo,
                    )
                self.assertIn(
                    "concurrent record_gates.py lock already held", str(lock_exc.exception)
                )
            finally:
                RECORDER.release_gate_lock(held_fd)
            self.assertTrue(fixed_lock.is_file())
            self.assertFalse((cand_dir / ".record_gates.lock").exists())

            with (
                mock.patch.object(
                    RECORDER, "collect_live_host_state", return_value=cand_manifest["host"]
                ),
                mock.patch.object(
                    RECORDER, "collect_measured_cpu_policies", return_value=cand_pols
                ),
            ):
                rc_rec = RECORDER.main(
                    [
                        "mini-local",
                        "--binary",
                        str(ext_launcher),
                        "--run-dir",
                        str(cand_dir),
                    ],
                    root_override=repo,
                )
            self.assertEqual(rc_rec, 0)
            self.assertFalse((cand_dir / ".record_gates.lock").exists())
            for expected_file in ("gates.json", "pbench-launch", "Cargo.lock.resolved", "suite.yaml"):
                self.assertTrue((cand_dir / expected_file).is_file(), expected_file)

            recorded = json.loads((cand_dir / "gates.json").read_text(encoding="utf-8"))
            self.assertEqual(
                recorded["cells"][split_cell]["cpu_engine_peak_windows"],
                ref_gates["cells"][split_cell]["cpu_engine_peak_windows"],
            )

            rc_eval, l_eval = CHECKER.evaluate(
                gates_yaml,
                t0_dir,
                cand_dir,
                t0_dir / "gates.json",
                cand_dir / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_eval, 0, l_eval)
            self.assertEqual(l_eval[-1], "VERDICT: PASS")

    def test_transient_git_and_parse_errors_are_not_gate_failures(self) -> None:
        from unittest import mock

        # (Round 62-P1) MemoryError while parsing a registration YAML propagates (exit 3), not None.
        ok_show = subprocess.CompletedProcess(["git"], 0, stdout="active_t0_baselines: {}\n", stderr="")
        with (
            mock.patch.object(CHECKER, "_run_subprocess_checked", return_value=ok_show),
            mock.patch.object(CHECKER.yaml, "safe_load", side_effect=MemoryError),
        ):
            with self.assertRaises(MemoryError):
                CHECKER.active_t0_entry_at_commit(REPO_ROOT, "0" * 40, "p", "s")

        # (Round 62-P1) git runs under the C locale, so a localized ESTALE is still classified.
        with tempfile.TemporaryDirectory() as tmp:
            fake_git = pathlib.Path(tmp) / "git"
            fake_git.write_text(
                "#!/bin/sh\n"
                'if [ "$LC_ALL" = C ]; then echo "fatal: Stale file handle" >&2;'
                ' else echo "fatal: Veraltete Dateizugriffsnummer" >&2; fi\nexit 128\n',
                encoding="utf-8",
            )
            fake_git.chmod(0o755)
            with self.assertRaises(CHECKER.TransientCheckerExecutionError):
                CHECKER._run_subprocess_checked(
                    [str(fake_git), "cat-file"],
                    capture_output=True,
                    text=True,
                    env={**os.environ, "LC_ALL": "de_DE.UTF-8", "LANG": "de_DE.UTF-8"},
                )

        # (Round 66-71) git's errno text is transient wherever git prints it: fatal, warning,
        # "remote:" relay, or the dynamic loader.
        with tempfile.TemporaryDirectory() as tmp:
            for name, line, rc, transient in (
                ("oom", "fatal: inflateInit: out of memory (no message)", 128, True),
                ("enfile", "fatal: unable to open index: Too many open files in system", 128, True),
                ("alt", "warning: unable to read alternates: Input/output error", 128, True),
                ("remote", "remote: error: unable to open loose object 1a: Input/output error", 128, True),
                ("ld", "git: error while loading shared libraries: libz.so.1: Input/output error", 127, True),
                ("ref", "fatal: 'refs/heads/x' - not a valid ref", 128, False),
            ):
                g = pathlib.Path(tmp) / name
                g.write_text(f'#!/bin/sh\necho "{line}" >&2\nexit {rc}\n', encoding="utf-8")
                g.chmod(0o755)
                if transient:
                    with self.assertRaises(CHECKER.TransientCheckerExecutionError):
                        CHECKER._run_subprocess_checked([str(g)], capture_output=True, text=True)
                else:
                    self.assertEqual(
                        CHECKER._run_subprocess_checked([str(g)], capture_output=True, text=True).returncode,
                        rc,
                    )

        # (Round 69-P2) An ESTALE stat of .git is a transient fault, not a harness mismatch.
        orig_stat = os.stat

        def stale_git(path, *a, **kw):
            if str(path).endswith(".git"):
                raise OSError(errno.ESTALE, "Stale file handle")
            return orig_stat(path, *a, **kw)

        with mock.patch.object(CHECKER.os, "stat", side_effect=stale_git):
            with self.assertRaises(OSError) as stale_exc:
                CHECKER.harness_measurement_sources_match(REPO_ROOT, "a" * 40, "b" * 40)
        self.assertTrue(CHECKER._is_transient_checker_error(stale_exc.exception))

        # (Round 68-P2) A certain comparability violation is reported before any git-backed
        # harness comparison, so a transient git fault cannot mask it.
        ident = {"commit": "a" * 40, "dirty": False}
        base_m = {"library": {"commit": "0" * 40}, "suite_id": "s1", "harness": ident, "toolkit": ident}
        cand_m = {**base_m, "suite_id": "s2"}
        with mock.patch.object(
            CHECKER,
            "harness_measurement_sources_match",
            side_effect=CHECKER.TransientCheckerExecutionError("simulated ESTALE"),
        ):
            comp = CHECKER.check_comparability(base_m, cand_m, {}, {}, "0" * 40, 72.0, repo_root=REPO_ROOT)
        self.assertTrue(any("suite_id mismatch" in e for e in comp), comp)

        # (Round 71-P1) A transient fault anywhere in the chain counts, including an ENOSPC
        # left only in the implicit context of a failed temp-dir cleanup.
        try:
            try:
                raise OSError(errno.ENOSPC, "No space left on device")
            except OSError:
                raise OSError(errno.ENOTEMPTY, "Directory not empty")
        except OSError as cleanup_exc:
            self.assertTrue(CHECKER._is_transient_checker_error(cleanup_exc))

    def test_git_lifecycle_t0_registration_harness_comparability_and_72h_refresh(self) -> None:
        from unittest import mock
        from campaign_toolkit import pin_recorded

        extern_src = REPO_ROOT / "extern" / "pencil-rs"
        self.assertTrue((extern_src / ".git").exists(), f"missing {extern_src}")

        def git_env_at(iso_ts: str) -> dict[str, str]:
            return {
                **os.environ,
                "GIT_AUTHOR_DATE": iso_ts,
                "GIT_COMMITTER_DATE": iso_ts,
            }

        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp) / "full-lifecycle-repo"
            repo.mkdir(parents=True, exist_ok=True)
            for rel_dir in ("benchmarks", "scripts", "pins", "pbench"):
                shutil.copytree(REPO_ROOT / rel_dir, repo / rel_dir)
            for rel_file in (".gitignore", "Cargo.toml", "Cargo.lock", "requirements.txt"):
                shutil.copyfile(REPO_ROOT / rel_file, repo / rel_file)
            (repo / "result").mkdir(parents=True, exist_ok=True)
            ext_clone = repo / "extern" / "pencil-rs"
            ext_clone.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "clone", "-q", "--local", str(extern_src), str(ext_clone)],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(ext_clone), "config", "user.email", "ci@example.com"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(ext_clone), "config", "user.name", "CI"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(ext_clone), "checkout", "-q", "-B", "work", T0_SHA],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(ext_clone), "commit", "-q", "--allow-empty", "-m", "cand1"],
                check=True,
                env=git_env_at("2026-12-07T00:08:00Z"),
            )
            cand1_sha = subprocess.run(
                ["git", "-C", str(ext_clone), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(ext_clone), "commit", "-q", "--allow-empty", "-m", "cand2"],
                check=True,
                env=git_env_at("2026-12-10T01:12:00Z"),
            )
            cand2_sha = subprocess.run(
                ["git", "-C", str(ext_clone), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(ext_clone), "checkout", "-q", T0_SHA],
                check=True,
            )

            subprocess.run(["git", "-C", str(repo), "init", "-q", "-b", "main"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "config", "user.email", "ci@example.com"], check=True
            )
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "CI"], check=True)
            self.assertEqual(gen_index.main(["--write"], root=repo), 0)
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "H0 initial harness"],
                check=True,
                env=git_env_at("2026-12-07T00:00:00Z"),
            )
            h0 = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h0],
                check=True,
            )

            gates_yaml = repo / "benchmarks" / "t0-gates.yaml"
            sdir = repo / "data" / "results" / "xeon6226r-cpu" / "pencil-local"

            with mock.patch.dict(os.environ, {"CAMPAIGN_ROOT": str(repo)}):
                # Stage 1: Record T0_1 at H0, publish report, register active_t0_baselines, merge as H1.
                t0_1 = sdir / "20261207T000100Z"
                write_eight_set_local_run(
                    repo,
                    t0_1,
                    commit=T0_SHA,
                    timestamp="2026-12-07T00:01:00Z",
                    harness_commit=h0,
                )
                self.assertEqual(report_run.main(["--run-dir", str(t0_1)], root=repo), 0)
                self.assertEqual(PUBLISHER.main([str(t0_1)], root=repo), 0)
                self.assertEqual(gen_index.main(["--write"], root=repo), 0)
                self.assertEqual(PINNER.main([str(t0_1), "--gates", str(gates_yaml)]), 0)
                subprocess.run(
                    ["git", "-C", str(repo), "add", "data/results", "result", "benchmarks/t0-gates.yaml"],
                    check=True,
                )
                subprocess.run(
                    ["git", "-C", str(repo), "commit", "-q", "-m", "H1 register T0_1 on main"],
                    check=True,
                    env=git_env_at("2026-12-07T00:05:00Z"),
                )
                h1 = subprocess.run(
                    ["git", "-C", str(repo), "rev-parse", "HEAD"],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()
                self.assertNotEqual(h1, h0)
                subprocess.run(
                    ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h1],
                    check=True,
                )
                self.assertEqual(check_generated.main(["--all"], root=repo), 0)
                self.assertEqual(pin_recorded.campaign_problems(), [])

                # Stage 2: Candidate #1 measured on H1 (after T0_1 registration commit advanced HEAD).
                m_t0_1 = yaml.safe_load((t0_1 / "run.yaml").read_text(encoding="utf-8"))
                g_t0_1 = json.loads((t0_1 / "gates.json").read_text(encoding="utf-8"))
                sel_dir, sel_ev_sha, sel_reg_cm = RUNNER.select_premeasurement_t0_baseline(
                    repo,
                    CHECKER,
                    RECORDER,
                    "xeon6226r-cpu",
                    "pencil-local",
                    T0_SHA,
                    None,
                    g_t0_1["measured_cpu_policies"],
                    candidate_args=["xeon6226r-cpu", "pencil-local", "--aa", "8"],
                    now_utc=datetime.datetime.fromisoformat("2026-12-07T00:10:00+00:00"),
                    live_host=m_t0_1["host"],
                    live_rustc_first=g_t0_1["build_rustc"],
                )
                self.assertEqual(sel_dir, t0_1.resolve())
                self.assertEqual(sel_ev_sha, CHECKER.compute_t0_evidence_sha256(t0_1))
                self.assertEqual(sel_reg_cm, h1)

                subprocess.run(
                    ["git", "-C", str(ext_clone), "checkout", "-q", cand1_sha], check=True
                )
                cand_1 = sdir / "20261207T001200Z"
                write_eight_set_local_run(
                    repo,
                    cand_1,
                    commit=cand1_sha,
                    elf_sha="c" * 64,
                    timestamp="2026-12-07T00:12:00Z",
                    harness_commit=h1,
                    paired_t0_dir=t0_1,
                    t0_registration_commit=h1,
                    register_active_t0=False,
                )
                rc_c1_pr, l_c1_pr = CHECKER.evaluate(
                    gates_yaml,
                    t0_1,
                    cand_1,
                    t0_1 / "gates.json",
                    cand_1 / "gates.json",
                    repo_root=repo,
                    trusted_gates_ref="origin/main",
                    require_current_active_t0=True,
                )
                self.assertEqual(rc_c1_pr, 0, l_c1_pr)
                self.assertEqual(report_run.main(["--run-dir", str(cand_1)], root=repo), 0)
                self.assertEqual(PUBLISHER.main([str(cand_1)], root=repo), 0)
                (repo / "pins" / "pencil-rs.rev").write_text(f"{cand1_sha}\n", encoding="utf-8")
                self.assertEqual(gen_index.main(["--write"], root=repo), 0)
                subprocess.run(
                    ["git", "-C", str(repo), "add", "data/results", "result", "pins/pencil-rs.rev"],
                    check=True,
                )
                subprocess.run(
                    ["git", "-C", str(repo), "commit", "-q", "-m", "H2 merge Candidate #1"],
                    check=True,
                    env=git_env_at("2026-12-07T00:15:00Z"),
                )
                h2 = subprocess.run(
                    ["git", "-C", str(repo), "rev-parse", "HEAD"],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()
                subprocess.run(
                    ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h2],
                    check=True,
                )
                self.assertEqual(check_generated.main(["--all"], root=repo), 0)
                self.assertEqual(pin_recorded.campaign_problems(), [])

                # Stage 2b: Changing measurement-affecting pbench source requires a fresh T0.
                subprocess.run(
                    ["git", "-C", str(repo), "checkout", "-q", "-b", "pbench-drift", h2],
                    check=True,
                )
                pbench_main = repo / "pbench" / "src" / "main.rs"
                pbench_main.write_text(
                    pbench_main.read_text(encoding="utf-8") + "\n// measurement harness edit\n",
                    encoding="utf-8",
                )
                subprocess.run(["git", "-C", str(repo), "add", "pbench/src/main.rs"], check=True)
                subprocess.run(
                    ["git", "-C", str(repo), "commit", "-q", "-m", "edit pbench"],
                    check=True,
                    env=git_env_at("2026-12-07T00:18:00Z"),
                )
                h_drift = subprocess.run(
                    ["git", "-C", str(repo), "rev-parse", "HEAD"],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()
                with self.assertRaises(SystemExit) as drift_pre_exc:
                    RUNNER.select_premeasurement_t0_baseline(
                        repo,
                        CHECKER,
                        RECORDER,
                        "xeon6226r-cpu",
                        "pencil-local",
                        T0_SHA,
                        None,
                        g_t0_1["measured_cpu_policies"],
                        candidate_args=["xeon6226r-cpu", "pencil-local", "--aa", "8"],
                        now_utc=datetime.datetime.fromisoformat("2026-12-07T00:20:00+00:00"),
                        live_host=m_t0_1["host"],
                        live_rustc_first=g_t0_1["build_rustc"],
                    )
                self.assertIn("measurement-affecting paths", str(drift_pre_exc.exception))
                cand_drift = pathlib.Path(tmp) / "cand-drift-out"
                write_eight_set_local_run(
                    repo,
                    cand_drift,
                    commit=cand1_sha,
                    elf_sha="9" * 64,
                    timestamp="2026-12-07T00:20:00Z",
                    harness_commit=h_drift,
                    paired_t0_dir=t0_1,
                    t0_registration_commit=h1,
                    register_active_t0=False,
                )
                rc_drift, l_drift = CHECKER.evaluate(
                    gates_yaml,
                    t0_1,
                    cand_drift,
                    t0_1 / "gates.json",
                    cand_drift / "gates.json",
                    repo_root=repo,
                    trusted_gates_ref="origin/main",
                )
                self.assertEqual(rc_drift, 1, l_drift)
                self.assertTrue(
                    any("measurement-affecting paths" in line for line in l_drift), l_drift
                )
                subprocess.run(["git", "-C", str(repo), "checkout", "-q", "main"], check=True)

                # Stage 3: 72-hour T0_2 refresh (raw evidence + active_t0_baselines update; result/ stays at cand1).
                t0_2 = sdir / "20261210T010500Z"
                write_eight_set_local_run(
                    repo,
                    t0_2,
                    commit=T0_SHA,
                    timestamp="2026-12-10T01:05:00Z",
                    harness_commit=h2,
                )
                self.assertEqual(PINNER.main([str(t0_2), "--gates", str(gates_yaml)]), 0)
                # Before H3 merges (PR CI against origin/main=H2): historical cand_1 still passes!
                rc_c1_refresh_pr, l_c1_refresh_pr = CHECKER.evaluate(
                    gates_yaml,
                    t0_1,
                    cand_1,
                    t0_1 / "gates.json",
                    cand_1 / "gates.json",
                    repo_root=repo,
                    trusted_gates_ref="origin/main",
                    require_current_active_t0=False,
                )
                self.assertEqual(rc_c1_refresh_pr, 0, l_c1_refresh_pr)

                subprocess.run(
                    ["git", "-C", str(repo), "add", "data/results", "benchmarks/t0-gates.yaml"],
                    check=True,
                )
                subprocess.run(
                    ["git", "-C", str(repo), "commit", "-q", "-m", "H3 refresh active T0_2"],
                    check=True,
                    env=git_env_at("2026-12-10T01:10:00Z"),
                )
                h3 = subprocess.run(
                    ["git", "-C", str(repo), "rev-parse", "HEAD"],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()
                subprocess.run(
                    ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h3],
                    check=True,
                )
                self.assertEqual(
                    validate_run.main(
                        [str(p) for p in sorted(sdir.glob("*/run.yaml"))], root=repo
                    ),
                    0,
                )
                self.assertEqual(check_generated.main(["--all"], root=repo), 0)
                self.assertEqual(pin_recorded.campaign_problems(), [])

                # Historical cand_1 passes with require_current_active_t0=False / --allow-historical-active-t0,
                # while a new PR modifying/adding a candidate bound to superseded T0_1 fails.
                resolved_hist = CHECKER.resolve_t0_baseline_run(
                    repo,
                    cand_1,
                    gates_yaml,
                    require_pinned=True,
                    trusted_gates_ref="origin/main",
                    require_current_active_t0=False,
                )
                self.assertEqual(resolved_hist.resolve(), t0_1.resolve())
                self.assertEqual(
                    CHECKER.main(
                        [
                            "--gates",
                            str(gates_yaml),
                            "--candidate-run",
                            str(cand_1),
                            "--trusted-gates-ref",
                            "origin/main",
                            "--allow-historical-active-t0",
                        ]
                    ),
                    0,
                )
                rc_c1_as_new, l_c1_as_new = CHECKER.evaluate(
                    gates_yaml,
                    t0_1,
                    cand_1,
                    t0_1 / "gates.json",
                    cand_1 / "gates.json",
                    repo_root=repo,
                    trusted_gates_ref="origin/main",
                    require_current_active_t0=True,
                )
                self.assertEqual(rc_c1_as_new, 1, l_c1_as_new)
                self.assertTrue(
                    any("active_t0_baselines" in line for line in l_c1_as_new), l_c1_as_new
                )

                # Stage 4: Candidate #2 bound to refreshed T0_2 (H3) passes and advances pin.
                subprocess.run(
                    ["git", "-C", str(ext_clone), "checkout", "-q", cand2_sha], check=True
                )
                cand_2 = sdir / "20261210T012000Z"
                write_eight_set_local_run(
                    repo,
                    cand_2,
                    commit=cand2_sha,
                    elf_sha="d" * 64,
                    timestamp="2026-12-10T01:20:00Z",
                    harness_commit=h3,
                    paired_t0_dir=t0_2,
                    t0_registration_commit=h3,
                    register_active_t0=False,
                )
                rc_c2_pr, l_c2_pr = CHECKER.evaluate(
                    gates_yaml,
                    t0_2,
                    cand_2,
                    t0_2 / "gates.json",
                    cand_2 / "gates.json",
                    repo_root=repo,
                    trusted_gates_ref="origin/main",
                    require_current_active_t0=True,
                )
                self.assertEqual(rc_c2_pr, 0, l_c2_pr)
                self.assertEqual(report_run.main(["--run-dir", str(cand_2)], root=repo), 0)
                self.assertEqual(PUBLISHER.main([str(cand_2)], root=repo), 0)
                (repo / "pins" / "pencil-rs.rev").write_text(f"{cand2_sha}\n", encoding="utf-8")
                self.assertEqual(gen_index.main(["--write"], root=repo), 0)
                self.assertEqual(check_generated.main(["--all"], root=repo), 0)
                self.assertEqual(pin_recorded.campaign_problems(), [])

    def test_late_t0_registration_and_side_branch_backdate_rejected(self) -> None:
        def git_env_at(iso_ts: str) -> dict[str, str]:
            return {
                **os.environ,
                "GIT_AUTHOR_DATE": iso_ts,
                "GIT_COMMITTER_DATE": iso_ts,
            }

        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp) / "late-reg-repo"
            gates_yaml = setup_mini_repo(repo)
            shutil.copyfile(
                REPO_ROOT / "benchmarks" / "campaign.yaml",
                repo / "benchmarks" / "campaign.yaml",
            )
            subprocess.run(["git", "-C", str(repo), "init", "-q", "-b", "main"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "config", "user.email", "ci@example.com"], check=True
            )
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "CI"], check=True)
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "H0 init"],
                check=True,
                env=git_env_at("2026-12-07T00:00:00Z"),
            )
            h0 = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()

            sdir = repo / "data" / "results" / "xeon6226r-cpu" / "mini-local"
            t0_late = sdir / "20261207T000100Z"
            write_declared_suite_run(
                repo,
                t0_late,
                "mini-local",
                timestamp="2026-12-07T00:01:00Z",
                harness_commit=h0,
            )

            # Case A: Candidate measured at 00:10Z BEFORE T0 was registered on main at 00:20Z.
            self.assertEqual(PINNER.main([str(t0_late), "--gates", str(gates_yaml)]), 0)
            subprocess.run(
                ["git", "-C", str(repo), "add", "benchmarks/t0-gates.yaml"], check=True
            )
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "H_late T0 PR merged after cand"],
                check=True,
                env=git_env_at("2026-12-07T00:20:00Z"),
            )
            h_late = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()

            # Case A1: Candidate recorded before T0 registration commit existed in harness.commit (h0 != h_late).
            cand_pre_harness = sdir / "20261207T000900Z"
            write_declared_suite_run(
                repo,
                cand_pre_harness,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                timestamp="2026-12-07T00:09:00Z",
                harness_commit=h0,
                paired_t0_dir=t0_late,
                t0_registration_commit=h_late,
                register_active_t0=False,
            )
            rc_pre_h, l_pre_h = CHECKER.evaluate(
                gates_yaml,
                t0_late,
                cand_pre_harness,
                t0_late / "gates.json",
                cand_pre_harness / "gates.json",
                repo_root=repo,
                trusted_gates_ref=h_late,
            )
            self.assertEqual(rc_pre_h, 1, l_pre_h)
            self.assertTrue(
                any("not an ancestor of candidate harness.commit" in line for line in l_pre_h),
                l_pre_h,
            )

            # Case A2: Candidate measured at 00:10Z (even if harness_commit was forged to h_late at 00:20Z).
            cand_early = sdir / "20261207T001000Z"
            write_declared_suite_run(
                repo,
                cand_early,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                timestamp="2026-12-07T00:10:00Z",
                harness_commit=h_late,
                paired_t0_dir=t0_late,
                t0_registration_commit=h_late,
                register_active_t0=False,
            )
            rc_late, l_late = CHECKER.evaluate(
                gates_yaml,
                t0_late,
                cand_early,
                t0_late / "gates.json",
                cand_early / "gates.json",
                repo_root=repo,
                trusted_gates_ref=h_late,
            )
            self.assertEqual(rc_late, 1, l_late)
            self.assertTrue(
                any(
                    "precedes T0 registration commit timestamp on main" in line
                    for line in l_late
                ),
                l_late,
            )

            # Case A3: Non-activation descendant commit (did not introduce active_t0_baselines entry) rejected.
            (repo / "README.txt").write_text("unrelated docs change\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "README.txt"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "unrelated docs commit"],
                check=True,
                env=git_env_at("2026-12-07T00:22:00Z"),
            )
            h_non_activation = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            cand_non_act = sdir / "20261207T003000Z"
            write_declared_suite_run(
                repo,
                cand_non_act,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                timestamp="2026-12-07T00:30:00Z",
                harness_commit=h_non_activation,
                paired_t0_dir=t0_late,
                t0_registration_commit=h_non_activation,
                register_active_t0=False,
            )
            rc_non_act, l_non_act = CHECKER.evaluate(
                gates_yaml,
                t0_late,
                cand_non_act,
                t0_late / "gates.json",
                cand_non_act / "gates.json",
                repo_root=repo,
                trusted_gates_ref=h_non_activation,
            )
            self.assertEqual(rc_non_act, 1, l_non_act)
            self.assertTrue(
                any("did not activate" in line for line in l_non_act),
                l_non_act,
            )

            # Case A4: Unmerged feature/dev branch registration rejected even with default trusted_gates_ref=None,
            # and PR targeting origin/dev still enforces origin/main for registration.
            subprocess.run(["git", "-C", str(repo), "reset", "-q", "--hard", h0], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h0],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "-b", "dev", h0], check=True
            )
            self.assertEqual(PINNER.main([str(t0_late), "--gates", str(gates_yaml)]), 0)
            subprocess.run(
                ["git", "-C", str(repo), "add", "benchmarks/t0-gates.yaml"], check=True
            )
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "unmerged T0 on dev"],
                check=True,
                env=git_env_at("2026-12-07T00:05:00Z"),
            )
            h_dev = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/dev", h_dev],
                check=True,
            )
            cand_unmerged = sdir / "20261207T001500Z"
            write_declared_suite_run(
                repo,
                cand_unmerged,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                timestamp="2026-12-07T00:15:00Z",
                harness_commit=h_dev,
                paired_t0_dir=t0_late,
                t0_registration_commit=h_dev,
                register_active_t0=False,
            )
            # Default CLI (trusted_gates_ref=None, trusted_main_ref=None) rejects because origin/main=h0 lacks h_dev!
            rc_def_unm, l_def_unm = CHECKER.evaluate(
                gates_yaml,
                t0_late,
                cand_unmerged,
                t0_late / "gates.json",
                cand_unmerged / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_def_unm, 1, l_def_unm)
            self.assertTrue(
                any("trusted main t0-gates.yaml active_t0_baselines" in line for line in l_def_unm),
                l_def_unm,
            )
            rc_hist_unm, l_hist_unm = CHECKER.evaluate(
                gates_yaml,
                t0_late,
                cand_unmerged,
                t0_late / "gates.json",
                cand_unmerged / "gates.json",
                repo_root=repo,
                require_current_active_t0=False,
            )
            self.assertEqual(rc_hist_unm, 1, l_hist_unm)
            self.assertTrue(
                any("not on the first-parent lineage of trusted main ref" in line for line in l_hist_unm),
                l_hist_unm,
            )
            # PR targeting origin/dev via validate_repository_evidence also rejects because trusted_main_ref="origin/main"!
            subprocess.run(["git", "-C", str(repo), "add", "data/results"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "cand on dev PR"],
                check=True,
                env=git_env_at("2026-12-07T00:16:00Z"),
            )
            with self.assertRaises(ValueError) as dev_pr_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    trusted_policy_ref="origin/dev",
                    trusted_main_ref="origin/main",
                    run_toolkit_checks=False,
                )
            self.assertIn("trusted main t0-gates.yaml active_t0_baselines", str(dev_pr_exc.exception))
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "-d", "refs/remotes/origin/main"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "-d", "refs/remotes/origin/dev"],
                check=True,
            )
            subprocess.run(["git", "-C", str(repo), "checkout", "-q", "main"], check=True)
            shutil.rmtree(repo / "data", ignore_errors=True)
            write_declared_suite_run(
                repo,
                t0_late,
                "mini-local",
                timestamp="2026-12-07T00:01:00Z",
                harness_commit=h0,
            )

            # Case B: Backdated side-branch commit B_side (00:02Z) merged onto main via --no-ff at 00:25Z.
            subprocess.run(["git", "-C", str(repo), "reset", "-q", "--hard", h0], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "-b", "side-t0", h0], check=True
            )
            self.assertEqual(PINNER.main([str(t0_late), "--gates", str(gates_yaml)]), 0)
            subprocess.run(
                ["git", "-C", str(repo), "add", "benchmarks/t0-gates.yaml"], check=True
            )
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "backdated side T0"],
                check=True,
                env=git_env_at("2026-12-07T00:02:00Z"),
            )
            b_side = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(["git", "-C", str(repo), "checkout", "-q", "main"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "merge", "-q", "--no-ff", "side-t0", "-m", "merge side-t0"],
                check=True,
                env=git_env_at("2026-12-07T00:25:00Z"),
            )
            m_late = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()

            cand_side = sdir / "20261207T001100Z"
            write_declared_suite_run(
                repo,
                cand_side,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                timestamp="2026-12-07T00:11:00Z",
                harness_commit=h0,
                paired_t0_dir=t0_late,
                t0_registration_commit=b_side,
                register_active_t0=False,
            )
            rc_side, l_side = CHECKER.evaluate(
                gates_yaml,
                t0_late,
                cand_side,
                t0_late / "gates.json",
                cand_side / "gates.json",
                repo_root=repo,
                trusted_gates_ref=m_late,
            )
            self.assertEqual(rc_side, 1, l_side)
            self.assertTrue(
                any("not on the first-parent lineage" in line for line in l_side), l_side
            )

    def test_record_gates_keyboard_interrupt_rollback_and_dead_pid_txn_recovery(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            tdir = pathlib.Path(tmp) / "txn-test"
            tdir.mkdir(parents=True, exist_ok=True)
            f1 = tdir / "pbench-launch"
            f2 = tdir / "Cargo.lock.resolved"
            f3 = tdir / "gates.json"

            # Interrupt AFTER os.link(tmp_path, dest) has already created f2 on disk
            # (inside os.unlink() of .tmp.Cargo.lock.resolved.* before _link_staged_temp_file returns!).
            orig_os_unlink = os.unlink
            triggered = False

            def interrupt_after_second_link(p: object, *a: object, **kw: object) -> None:
                nonlocal triggered
                orig_os_unlink(p, *a, **kw)  # type: ignore[arg-type]
                if not triggered and pathlib.Path(str(p)).name.startswith(".tmp.Cargo.lock.resolved."):
                    triggered = True
                    # At this instant f2 is ALREADY hard-linked on disk!
                    assert f2.exists(), "expected os.link to have already linked f2"
                    raise KeyboardInterrupt("simulated Ctrl-C right after os.link")

            with mock.patch("os.unlink", side_effect=interrupt_after_second_link):
                with self.assertRaises(KeyboardInterrupt):
                    RECORDER.commit_new_files_transaction(
                        [
                            (f1, b"launcher\n", 0o755),
                            (f2, b"lock\n", 0o644),
                            (f3, b"{}\n", 0o644),
                        ],
                        txn_dir=tdir,
                    )
            self.assertTrue(triggered)
            self.assertFalse(f1.exists())
            self.assertFalse(f2.exists())
            self.assertFalse(f3.exists())
            self.assertFalse((tdir / ".record_gates.txn").exists())

            # Simulate SIGKILL leaving uncommitted .record_gates.txn (no gates.json), plus
            # concurrent flock contention on fixed lockfile inode without unlink races.
            (tdir / "run.yaml").write_text("keep: true\n", encoding="utf-8")
            f1.write_text("partial-launcher\n", encoding="utf-8")
            partial_guard = tdir / "gates-local-1d-1t.guard"
            partial_guard.write_text("partial-guard\n", encoding="utf-8")
            foreign_tmp = tdir / ".tmp.pbench-launch.foreign999"
            foreign_tmp.write_text("other-writer-tmp\n", encoding="utf-8")
            st_f1 = os.lstat(f1)
            st_pg = os.lstat(partial_guard)
            (tdir / ".record_gates.txn").write_text(
                "#record_gates_txn_v2\n"
                f"{int(st_f1.st_dev)} {int(st_f1.st_ino)} .tmp.pbench-launch.own1 pbench-launch\n"
                f"{int(st_pg.st_dev)} {int(st_pg.st_ino)} .tmp.gates-local-1d-1t.guard.own2 gates-local-1d-1t.guard\n"
                f"{int(st_f1.st_dev)} 999999999 .tmp.gates.json.own3 gates.json\n",
                encoding="utf-8",
            )
            lock_path = RECORDER.fixed_gate_lock_path(pathlib.Path(tmp), tdir)
            fd1 = RECORDER.acquire_gate_lock(lock_path, tdir)
            try:
                lock_ino = os.stat(lock_path).st_ino
                self.assertFalse(f1.exists())
                self.assertFalse(partial_guard.exists())
                self.assertTrue(foreign_tmp.is_file())
                self.assertFalse((tdir / ".record_gates.txn").exists())
                self.assertTrue((tdir / "run.yaml").is_file())
                # A second concurrent caller hits EWOULDBLOCK on the exact same inode without unlinking it.
                with self.assertRaises(SystemExit) as conc_exc:
                    RECORDER.acquire_gate_lock(lock_path, tdir)
                self.assertIn("concurrent record_gates.py lock already held", str(conc_exc.exception))
                self.assertEqual(os.stat(lock_path).st_ino, lock_ino)
            finally:
                RECORDER.release_gate_lock(fd1)
            foreign_tmp.unlink()
            self.assertEqual(os.stat(lock_path).st_ino, lock_ino)

    def test_post_t0_distributed_inplace_policy_and_live_pbench_gates(self) -> None:
        def git_env_at(iso_ts: str) -> dict[str, str]:
            return {
                **os.environ,
                "GIT_AUTHOR_DATE": iso_ts,
                "GIT_COMMITTER_DATE": iso_ts,
            }

        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp) / "post-t0-inplace"
            gates_yaml = setup_mini_repo(repo)
            subprocess.run(["git", "-C", str(repo), "init", "-q", "-b", "main"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "config", "user.email", "test@example.com"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "config", "user.name", "Test"],
                check=True,
            )
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "init mini-dist harness"],
                check=True,
                env=git_env_at("2026-12-06T23:50:00Z"),
            )
            h_init = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()

            sdir = repo / "data" / "results" / "xeon6226r-cpu" / "mini-dist"
            base = sdir / "20261207T000000Z"
            write_declared_suite_run(
                repo,
                base,
                "mini-dist",
                commit=T0_SHA,
                timestamp="2026-12-07T00:00:00Z",
                harness_commit=h_init,
            )
            self.assertEqual(PINNER.main([str(base), "--gates", str(gates_yaml)]), 0)
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "register T0 baseline on main"],
                check=True,
                env=git_env_at("2026-12-07T00:05:00Z"),
            )
            h_t0 = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h_t0],
                check=True,
            )

            ip_keys = [
                f"dist-3d/dist_c2c_inplace_p2p/f64//{sz}/{sz}/{sz}/1/{eng}/4"
                for sz in ("32", "64")
                for eng in ("rustfft", "fftw")
            ]

            # Default thresholds.distributed_inplace_independent_inv_first={}:
            # post-T0 commits (e.g. D1/D2 prior to E0/E1 ManyPencilArray migration) emit
            # inv_first_independent=False on stateful *_inplace_* cells and pass.
            cand_d1 = sdir / "20261207T010000Z"
            write_declared_suite_run(
                repo,
                cand_d1,
                "mini-dist",
                commit="b" * 40,
                elf_sha="c" * 64,
                timestamp="2026-12-07T01:00:00Z",
                harness_commit=h_t0,
                paired_t0_dir=base,
                t0_registration_commit=h_t0,
                register_active_t0=False,
            )
            rc_d1, l_d1 = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_d1,
                base / "gates.json",
                cand_d1 / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_d1, 0, l_d1)
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "land historical D1 run on main"],
                check=True,
                env=git_env_at("2026-12-07T01:05:00Z"),
            )
            h_d1 = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h_d1],
                check=True,
            )

            # Once a family is activated in distributed_inplace_independent_inv_first (E0/E1):
            # - committed historical D1 run listed in exempt_historical_runs STILL PASSES,
            # - a new run reusing D1's library_commit ("b"*40) is REJECTED,
            # - an untracked working-tree run added to exempt_historical_runs is REJECTED,
            # - any modification inside the exempted historical run directory is REJECTED,
            # - any new candidate (commit="9"*40) emitting inv_first_independent=False is REJECTED,
            # - and a new candidate (commit="d"*40) emitting inv_first_independent=True PASSES!
            d1_gates_sha = hashlib.sha256((cand_d1 / "gates.json").read_bytes()).hexdigest()
            d1_exempt_entry = {
                "run": "xeon6226r-cpu/mini-dist/20261207T010000Z",
                "library_commit": "b" * 40,
                "gates_sha256": d1_gates_sha,
            }
            e1_cfg = yaml.safe_load(gates_yaml.read_text(encoding="utf-8"))
            e1_cfg["thresholds"]["distributed_inplace_independent_inv_first"] = {
                "dist_c2c_inplace_p2p": {"exempt_historical_runs": [d1_exempt_entry]}
            }
            gates_yaml.write_text(
                yaml.safe_dump(e1_cfg, sort_keys=False), encoding="utf-8"
            )
            subprocess.run(["git", "-C", str(repo), "add", "benchmarks/t0-gates.yaml"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "activate E1 inplace policy"],
                check=True,
                env=git_env_at("2026-12-07T01:10:00Z"),
            )
            h_e1 = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h_e1],
                check=True,
            )

            rc_d1_exempt, l_d1_exempt = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_d1,
                base / "gates.json",
                cand_d1 / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_d1_exempt, 0, l_d1_exempt)
            CHECKER.validate_repository_evidence(repo, gates_yaml, run_toolkit_checks=False)

            # Misspelled distributed inplace family name (even containing _inplace_) in policy must be rejected!
            typo_cfg = yaml.safe_load(gates_yaml.read_text(encoding="utf-8"))
            typo_cfg["thresholds"]["distributed_inplace_independent_inv_first"][
                "dist_c2c_inplace_pp2"
            ] = {"exempt_historical_runs": []}
            typo_gates = repo / "benchmarks" / "t0-gates-typo.yaml"
            typo_gates.write_text(
                yaml.safe_dump(typo_cfg, sort_keys=False), encoding="utf-8"
            )
            rc_typo, l_typo = CHECKER.evaluate(
                typo_gates,
                base,
                cand_d1,
                base / "gates.json",
                cand_d1 / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_typo, 1, l_typo)
            self.assertTrue(
                any("unknown distributed *_inplace_* family" in line for line in l_typo),
                l_typo,
            )
            # Unapproved working-tree edit to mini-dist.yaml smuggling a fake family name must be rejected!
            orig_dist_suite = (repo / "benchmarks" / "suites" / "mini-dist.yaml").read_bytes()
            smug_suite = yaml.safe_load(orig_dist_suite.decode("utf-8"))
            smug_suite["family_groups"]["gdist"].append("dist_smuggled_inplace_p2p")
            (repo / "benchmarks" / "suites" / "mini-dist.yaml").write_text(
                yaml.safe_dump(smug_suite, sort_keys=False), encoding="utf-8"
            )
            smug_cfg = yaml.safe_load(gates_yaml.read_text(encoding="utf-8"))
            smug_cfg["thresholds"]["distributed_inplace_independent_inv_first"][
                "dist_smuggled_inplace_p2p"
            ] = {"exempt_historical_runs": []}
            smug_gates = repo / "benchmarks" / "t0-gates-smug.yaml"
            smug_gates.write_text(
                yaml.safe_dump(smug_cfg, sort_keys=False), encoding="utf-8"
            )
            rc_smug, l_smug = CHECKER.evaluate(
                smug_gates,
                base,
                cand_d1,
                base / "gates.json",
                cand_d1 / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_smug, 1, l_smug)
            self.assertTrue(
                any("approved_suite_sha256" in line for line in l_smug), l_smug
            )
            smug_gates.unlink()
            (repo / "benchmarks" / "suites" / "mini-dist.yaml").write_bytes(orig_dist_suite)

            # A non-git copy must FAIL CLOSED on exempt_historical_runs (cannot verify committed tree)!
            nongit_copy = pathlib.Path(tmp) / "post-t0-nongit"
            shutil.copytree(repo, nongit_copy, ignore=shutil.ignore_patterns(".git"))
            ng_sdir = nongit_copy / "data" / "results" / "xeon6226r-cpu" / "mini-dist"
            ng_base = ng_sdir / base.name
            ng_d1 = ng_sdir / cand_d1.name
            ng_gates = nongit_copy / "benchmarks" / "t0-gates.yaml"
            rc_ng, l_ng = CHECKER.evaluate(
                ng_gates,
                ng_base,
                ng_d1,
                ng_base / "gates.json",
                ng_d1 / "gates.json",
                repo_root=nongit_copy,
            )
            self.assertEqual(rc_ng, 1, l_ng)
            self.assertTrue(
                any("requires a git-backed repository" in line for line in l_ng), l_ng
            )
            with self.assertRaises(ValueError):
                CHECKER.validate_repository_evidence(
                    nongit_copy, ng_gates, run_toolkit_checks=False
                )
            shutil.rmtree(nongit_copy)

            # Tampering with an exempted historical run directory (even outside gates.json) must fail!
            extra_untracked = cand_d1 / "tampered.txt"
            extra_untracked.write_text("tamper\n", encoding="utf-8")
            rc_tamper, l_tamper = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_d1,
                base / "gates.json",
                cand_d1 / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_tamper, 1, l_tamper)
            extra_untracked.unlink()

            # New run reusing D1's library_commit ("b"*40) must NOT inherit D1's exemption!
            cand_reuse_sha = sdir / "20261207T011500Z"
            write_declared_suite_run(
                repo,
                cand_reuse_sha,
                "mini-dist",
                commit="b" * 40,
                elf_sha="c" * 64,
                timestamp="2026-12-07T01:15:00Z",
                harness_commit=h_e1,
                paired_t0_dir=base,
                t0_registration_commit=h_t0,
                register_active_t0=False,
            )
            rc_reuse, l_reuse = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_reuse_sha,
                base / "gates.json",
                cand_reuse_sha / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_reuse, 1, l_reuse)
            self.assertTrue(
                any("distributed_inplace_independent_inv_first" in line for line in l_reuse),
                l_reuse,
            )

            # Listing that uncommitted working-tree run in exempt_historical_runs must fail closed!
            untracked_cfg = yaml.safe_load(gates_yaml.read_text(encoding="utf-8"))
            untracked_cfg["thresholds"]["distributed_inplace_independent_inv_first"][
                "dist_c2c_inplace_p2p"
            ]["exempt_historical_runs"].append(
                {
                    "run": "xeon6226r-cpu/mini-dist/20261207T011500Z",
                    "library_commit": "b" * 40,
                    "gates_sha256": hashlib.sha256(
                        (cand_reuse_sha / "gates.json").read_bytes()
                    ).hexdigest(),
                }
            )
            untracked_gates_yaml = repo / "benchmarks" / "t0-gates-untracked.yaml"
            untracked_gates_yaml.write_text(
                yaml.safe_dump(untracked_cfg, sort_keys=False), encoding="utf-8"
            )
            rc_untracked, l_untracked = CHECKER.evaluate(
                untracked_gates_yaml,
                base,
                cand_reuse_sha,
                base / "gates.json",
                cand_reuse_sha / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_untracked, 1, l_untracked)
            self.assertTrue(
                any("committed git tree" in line for line in l_untracked), l_untracked
            )
            with self.assertRaises(ValueError):
                CHECKER.validate_repository_evidence(
                    repo, untracked_gates_yaml, run_toolkit_checks=False
                )
            untracked_gates_yaml.unlink()
            shutil.rmtree(cand_reuse_sha)
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "--", "data/results"],
                check=True,
            )

            cand_e1_bad = sdir / "20261207T013000Z"
            write_declared_suite_run(
                repo,
                cand_e1_bad,
                "mini-dist",
                commit="9" * 40,
                elf_sha="8" * 64,
                timestamp="2026-12-07T01:30:00Z",
                harness_commit=h_e1,
                paired_t0_dir=base,
                t0_registration_commit=h_t0,
                register_active_t0=False,
            )
            rc_e1_bad, l_e1_bad = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_e1_bad,
                base / "gates.json",
                cand_e1_bad / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_e1_bad, 1, l_e1_bad)
            self.assertTrue(
                any(
                    "distributed_inplace_independent_inv_first" in line
                    for line in l_e1_bad
                ),
                l_e1_bad,
            )
            shutil.rmtree(cand_e1_bad)
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "--", "data/results"],
                check=True,
            )

            cand_e1_ok = sdir / "20261207T020000Z"
            write_declared_suite_run(
                repo,
                cand_e1_ok,
                "mini-dist",
                commit="d" * 40,
                elf_sha="f" * 64,
                timestamp="2026-12-07T02:00:00Z",
                harness_commit=h_e1,
                paired_t0_dir=base,
                t0_registration_commit=h_t0,
                register_active_t0=False,
                gate_cell_overrides={
                    ckey: {"inv_first_independent": True, "inv_first_by_rank": [16, 16, 16, 16]}
                    for ckey in ip_keys
                },
            )
            rc_e1_ok, l_e1_ok = CHECKER.evaluate(
                gates_yaml,
                base,
                cand_e1_ok,
                base / "gates.json",
                cand_e1_ok / "gates.json",
                repo_root=repo,
            )
            self.assertEqual(rc_e1_ok, 0, l_e1_ok)

        # Build and execute real pbench-launch gates against explicit T0_SHA AND real upstream
        # stateful revision b7e4cd5e0c75b49ee893cac0893f874ddfeb1b7a of pencil-rs (distinct SHA
        # AND distinct git tree from T0), verifying raw library_commit/library_dirty, T0 local ND
        # 0-allocation, disjoint per-pairing BIN_DIRs, and 4-rank MPI gates parity!
        has_mpi_build = bool(
            shutil.which("mpicc") and shutil.which("mpiexec") and shutil.which("cargo")
        )
        if os.environ.get("PBENCH_REQUIRE_LIVE_MPI_TEST") == "1" and not has_mpi_build:
            self.fail("PBENCH_REQUIRE_LIVE_MPI_TEST=1 set but mpicc/mpiexec/cargo missing")
        if has_mpi_build:
            extern_src = REPO_ROOT / "extern" / "pencil-rs"
            post_rev = "b7e4cd5e0c75b49ee893cac0893f874ddfeb1b7a"
            self.assertNotEqual(post_rev, T0_SHA)
            live_verifier = load_script_module(
                "verify_live_gates_pair", "scripts/verify_live_gates_pair.py"
            )
            with tempfile.TemporaryDirectory() as btmp:
                broot = pathlib.Path(btmp)
                t0_exact_pencil = broot / "pencil-t0-exact"
                subprocess.run(
                    ["git", "clone", "-q", "--local", str(extern_src), str(t0_exact_pencil)],
                    check=True,
                )
                subprocess.run(
                    ["git", "-C", str(t0_exact_pencil), "checkout", "-q", T0_SHA],
                    check=True,
                )
                post_t0_pencil = broot / "pencil-post-t0"
                subprocess.run(
                    ["git", "clone", "-q", "--local", str(extern_src), str(post_t0_pencil)],
                    check=True,
                )
                subprocess.run(
                    ["git", "-C", str(post_t0_pencil), "checkout", "-q", post_rev],
                    check=True,
                )

                env_build = {
                    **os.environ,
                    "OMPI_MCA_btl_vader_single_copy_mechanism": "none",
                }
                t0_var = broot / "t0.env"
                post_var = broot / "post.env"
                subprocess.run(
                    [
                        str(REPO_ROOT / "scripts" / "build_for_pencil_rev.sh"),
                        str(t0_exact_pencil),
                        str(t0_var),
                        "pbench-launch",
                    ],
                    check=True,
                    env=env_build,
                    capture_output=True,
                )
                subprocess.run(
                    [
                        str(REPO_ROOT / "scripts" / "build_for_pencil_rev.sh"),
                        str(post_t0_pencil),
                        str(post_var),
                        "pbench-launch",
                    ],
                    check=True,
                    env=env_build,
                    capture_output=True,
                )

                def bin_dir_from_env(ef: pathlib.Path) -> pathlib.Path:
                    for ln in ef.read_text(encoding="utf-8").splitlines():
                        if ln.startswith("BIN_DIR="):
                            return pathlib.Path(ln.split("=", 1)[1].strip("'\""))
                    raise AssertionError(f"BIN_DIR missing in {ef}")

                t0_launch = bin_dir_from_env(t0_var) / "pbench-launch"
                post_launch = bin_dir_from_env(post_var) / "pbench-launch"
                # Two paired builds for the same candidate revision (e.g. local vs distributed suites)
                # must land in disjoint BIN_DIR directories without overwriting each other!
                post_p1_var = broot / "post-p1.env"
                post_p2_var = broot / "post-p2.env"
                subprocess.run(
                    [
                        str(REPO_ROOT / "scripts" / "build_for_pencil_rev.sh"),
                        str(post_t0_pencil),
                        str(post_p1_var),
                        "pbench-launch",
                    ],
                    check=True,
                    env={
                        **env_build,
                        "PBENCH_PAIRED_T0_RUN": "20261207T000100Z",
                        "PBENCH_PAIRED_T0_SHA256": "1" * 64,
                    },
                    capture_output=True,
                )
                subprocess.run(
                    [
                        str(REPO_ROOT / "scripts" / "build_for_pencil_rev.sh"),
                        str(post_t0_pencil),
                        str(post_p2_var),
                        "pbench-launch",
                    ],
                    check=True,
                    env={
                        **env_build,
                        "PBENCH_PAIRED_T0_RUN": "20261207T000200Z",
                        "PBENCH_PAIRED_T0_SHA256": "2" * 64,
                    },
                    capture_output=True,
                )
                p1_bin_dir = bin_dir_from_env(post_p1_var)
                p2_bin_dir = bin_dir_from_env(post_p2_var)
                self.assertNotEqual(p1_bin_dir, p2_bin_dir)
                # Even rebuilding the EXACT SAME pairing must publish into a brand-new immutable BIN_DIR!
                post_p1_again_var = broot / "post-p1-again.env"
                subprocess.run(
                    [
                        str(REPO_ROOT / "scripts" / "build_for_pencil_rev.sh"),
                        str(post_t0_pencil),
                        str(post_p1_again_var),
                        "pbench-launch",
                    ],
                    check=True,
                    env={
                        **env_build,
                        "PBENCH_PAIRED_T0_RUN": "20261207T000100Z",
                        "PBENCH_PAIRED_T0_SHA256": "1" * 64,
                    },
                    capture_output=True,
                )
                p1_again_bin_dir = bin_dir_from_env(post_p1_again_var)
                self.assertNotEqual(p1_bin_dir, p1_again_bin_dir)
                self.assertIn(
                    'EXPECTED_T0_RUN="20261207T000100Z"',
                    (p1_bin_dir / "pbench-launch").read_text(encoding="utf-8"),
                )
                self.assertIn(
                    'EXPECTED_T0_RUN="20261207T000200Z"',
                    (p2_bin_dir / "pbench-launch").read_text(encoding="utf-8"),
                )
                self.assertEqual(
                    RECORDER.query_binary_identity(t0_launch, False, False)["library_commit"],
                    T0_SHA,
                )
                self.assertEqual(
                    RECORDER.query_binary_identity(post_launch, False, False)["library_commit"],
                    post_rev,
                )

                # Verify T0 local ND c2c_nd_inplace 0-allocation gate in both verify and gates modes!
                t0_nd_verify_csv = broot / "verify-local-3d-t0.csv"
                t0_nd_gates_json = broot / "gates-local-3d-t0.json"
                subprocess.run(
                    [
                        str(t0_launch),
                        "verify",
                        "--threads",
                        "1",
                        "--regime",
                        "local-3d",
                        "--family",
                        "c2c_nd_inplace,local_transpose",
                        "--n",
                        "32x32x32,64x64x64",
                        "--batch",
                        "1",
                        "--dtype",
                        "f64",
                        "--rows",
                        "rustfft",
                        "--csv",
                        str(t0_nd_verify_csv),
                    ],
                    check=True,
                    env=env_build,
                    timeout=60,
                )
                subprocess.run(
                    [
                        str(t0_launch),
                        "gates",
                        "--threads",
                        "1",
                        "--regime",
                        "local-3d",
                        "--family",
                        "c2c_nd_inplace,local_transpose",
                        "--n",
                        "32x32x32,64x64x64",
                        "--batch",
                        "1",
                        "--dtype",
                        "f64",
                        "--rows",
                        "rustfft",
                        "--out",
                        str(t0_nd_gates_json),
                    ],
                    check=True,
                    env=env_build,
                    timeout=60,
                )
                live_verifier.verify_t0_local_zero_alloc_gates(
                    t0_nd_gates_json,
                    expected_t0_commit=T0_SHA,
                    expected_cells=4,
                )
                live_verifier.verify_local_policy_gates(
                    t0_nd_gates_json,
                    expected_commit=T0_SHA,
                    nd_candidate_families={"c2c_nd_inplace"},
                    expected_cells=4,
                )
                bad_local_cand = broot / "bad-local-cand.json"
                bad_payload = json.loads(t0_nd_gates_json.read_text(encoding="utf-8"))
                for ck, cm in bad_payload["cells"].items():
                    if "/local_transpose/" in ck:
                        cm["fwd_first_by_rank"] = [1]
                        cm["fwd_first_bytes_by_rank"] = [64]
                        break
                bad_local_cand.write_text(json.dumps(bad_payload), encoding="utf-8")
                with self.assertRaises(ValueError):
                    live_verifier.verify_local_policy_gates(
                        bad_local_cand,
                        expected_commit=T0_SHA,
                        nd_candidate_families={"c2c_nd_inplace"},
                        expected_cells=4,
                    )

                t0_out = broot / "live-t0-dist.json"
                post_out = broot / "live-post-dist.json"
                for lbin, ojson in ((t0_launch, t0_out), (post_launch, post_out)):
                    subprocess.run(
                        [
                            str(lbin),
                            "gates",
                            "--threads",
                            "4",
                            "--regime",
                            "dist-3d",
                            "--family",
                            "dist_c2c_p2p,dist_c2c_inplace_p2p",
                            "--n",
                            "32x32x32,64x64x64",
                            "--batch",
                            "1",
                            "--dtype",
                            "f64",
                            "--rows",
                            "rustfft",
                            "--out",
                            str(ojson),
                        ],
                        check=True,
                        env=env_build,
                        timeout=60,
                    )
                self.assertEqual(
                    live_verifier.main(
                        [
                            "--t0-dist-gates",
                            str(t0_out),
                            "--cand-dist-gates",
                            str(post_out),
                            "--expected-t0-commit",
                            T0_SHA,
                            "--expected-cand-commit",
                            post_rev,
                            "--ranks",
                            "4",
                        ]
                    ),
                    0,
                )
                t0_raw = json.loads(t0_out.read_text(encoding="utf-8"))
                post_raw = json.loads(post_out.read_text(encoding="utf-8"))
                self.assertEqual(t0_raw["library_commit"], T0_SHA)
                self.assertIs(t0_raw["library_dirty"], False)
                self.assertEqual(post_raw["library_commit"], post_rev)
                self.assertIs(post_raw["library_dirty"], False)
                t0_live = t0_raw["cells"]
                post_live = post_raw["cells"]
                for lbl, cells_map, is_t0_flag in (
                    ("live-t0", t0_live, True),
                    ("live-post-t0", post_live, False),
                ):
                    for ck, cm in sorted(cells_map.items()):
                        CHECKER.validate_gate_cell_structure(
                            lbl, ck, cm, is_t0_commit=is_t0_flag
                        )
                _, thresh_live = CHECKER.validate_gates_config(
                    yaml.safe_load(GATES_YAML.read_text(encoding="utf-8")), GATES_YAML
                )[1:]
                errs_t0_live, parsed_t0_live = CHECKER.check_intrinsic_allocations(
                    "live-t0", t0_live, thresh_live, is_t0_commit=True
                )
                errs_post_live, parsed_post_live = CHECKER.check_intrinsic_allocations(
                    "live-post-t0", post_live, thresh_live, is_t0_commit=False
                )
                self.assertEqual(errs_t0_live, [])
                self.assertEqual(errs_post_live, [])
                for ck in sorted(parsed_t0_live):
                    bt = parsed_t0_live[ck]
                    ct = parsed_post_live[ck]
                    for vec_idx in range(12):
                        self.assertEqual(ct[vec_idx], bt[vec_idx], (ck, vec_idx))

    def test_ci_repository_validator_non_ascii_paths_active_t0_commits_and_record_gates_harness_match(
        self,
    ) -> None:
        from unittest import mock

        def git_env_at(iso_ts: str) -> dict[str, str]:
            return {
                **os.environ,
                "GIT_AUTHOR_DATE": iso_ts,
                "GIT_COMMITTER_DATE": iso_ts,
            }

        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp) / "ci-val-repo"
            gates_yaml = setup_mini_repo(repo)
            for sname in ("check_t0_gates.py", "record_gates.py", "pin_active_t0.py"):
                shutil.copyfile(REPO_ROOT / "scripts" / sname, repo / "scripts" / sname)
            shutil.copyfile(
                REPO_ROOT / "benchmarks" / "campaign.yaml",
                repo / "benchmarks" / "campaign.yaml",
            )
            (repo / "benchmarks" / "scripts").mkdir(parents=True, exist_ok=True)
            mock_pinned = repo / "benchmarks" / "scripts" / "pinned.sh"
            mock_pinned.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                'cset="$1"; shift\n'
                '[[ "${1:-}" == "--" ]] && shift\n'
                'echo "pinned.sh: cpus=${cset} idle_window=3s max_busy=0.05 retries=3" >&2\n'
                '"$@"\n'
                'echo "pinned.sh: cpus ${cset} idle before and after (attempt 1)" >&2\n',
                encoding="utf-8",
            )
            mock_pinned.chmod(0o755)
            (repo / ".gitignore").write_text("/target/\n__pycache__/\n*.pyc\n", encoding="utf-8")

            subprocess.run(["git", "-C", str(repo), "init", "-q", "-b", "main"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "config", "user.email", "ci@example.com"], check=True
            )
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "CI"], check=True)
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "H0"],
                check=True,
                env=git_env_at("2026-12-07T00:00:00Z"),
            )
            h0 = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h0],
                check=True,
            )

            # 1. Empty manifests with non-empty active_t0_baselines must fail!
            bad_empty_cfg = yaml.safe_load(gates_yaml.read_text(encoding="utf-8"))
            bad_empty_cfg["active_t0_baselines"] = {
                "xeon6226r-cpu": {
                    "mini-local": {"run": "missing-t0", "evidence_sha256": "a" * 64}
                }
            }
            gates_yaml.write_text(
                yaml.safe_dump(bad_empty_cfg, sort_keys=False), encoding="utf-8"
            )
            with self.assertRaises(ValueError) as empty_act_exc:
                CHECKER.validate_repository_evidence(
                    repo, gates_yaml, run_toolkit_checks=False
                )
            self.assertIn("not a self-validated clean T0", str(empty_act_exc.exception))
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "--", "benchmarks/t0-gates.yaml"],
                check=True,
            )

            # 2. Register T0_1 at H1, merge Cand_1 at H2, refresh T0_2 at H3.
            sdir = repo / "data" / "results" / "xeon6226r-cpu" / "mini-local"
            t0_1 = sdir / "20261207T000100Z"
            write_declared_suite_run(
                repo,
                t0_1,
                "mini-local",
                commit=T0_SHA,
                timestamp="2026-12-07T00:01:00Z",
                harness_commit=h0,
            )
            self.assertEqual(PINNER.main([str(t0_1), "--gates", str(gates_yaml)]), 0)
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "H1 T0_1"],
                check=True,
                env=git_env_at("2026-12-07T00:05:00Z"),
            )
            h1 = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h1],
                check=True,
            )

            cand_1 = sdir / "20261207T001000Z"
            write_declared_suite_run(
                repo,
                cand_1,
                "mini-local",
                commit="b" * 40,
                elf_sha="c" * 64,
                timestamp="2026-12-07T00:10:00Z",
                harness_commit=h1,
                paired_t0_dir=t0_1,
                t0_registration_commit=h1,
                register_active_t0=False,
            )
            # Pinning a non-T0 candidate via pin_active_t0.py or policy PR must fail!
            self.assertEqual(PINNER.main([str(cand_1), "--gates", str(gates_yaml)]), 1)
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "H2 cand_1"],
                check=True,
                env=git_env_at("2026-12-07T00:15:00Z"),
            )
            h2 = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h2],
                check=True,
            )

            # Policy-only PR attempting to point active_t0_baselines at validated cand_1 must fail!
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "-b", "bad-policy-pr", h2],
                check=True,
            )
            bad_pol_cfg = yaml.safe_load(gates_yaml.read_text(encoding="utf-8"))
            bad_pol_cfg["active_t0_baselines"] = {
                "xeon6226r-cpu": {
                    "mini-local": {
                        "run": cand_1.name,
                        "evidence_sha256": CHECKER.compute_t0_evidence_sha256(cand_1),
                    }
                }
            }
            gates_yaml.write_text(
                yaml.safe_dump(bad_pol_cfg, sort_keys=False), encoding="utf-8"
            )
            subprocess.run(
                ["git", "-C", str(repo), "add", "benchmarks/t0-gates.yaml"], check=True
            )
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "point active T0 at cand_1"],
                check=True,
                env=git_env_at("2026-12-07T00:18:00Z"),
            )
            with self.assertRaises(ValueError) as bad_pol_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    trusted_policy_ref="origin/main",
                    trusted_main_ref="origin/main",
                    run_toolkit_checks=False,
                )
            self.assertIn("not a self-validated clean T0", str(bad_pol_exc.exception))
            subprocess.run(["git", "-C", str(repo), "checkout", "-q", "main"], check=True)

            # 3. Refresh T0_2 on main at H3, then open PR adding a NON-ASCII candidate run dir
            # bound to superseded T0_1: git diff --name-only -z MUST catch it as changed and reject!
            t0_2 = sdir / "20261208T010000Z"
            write_declared_suite_run(
                repo,
                t0_2,
                "mini-local",
                commit=T0_SHA,
                timestamp="2026-12-08T01:00:00Z",
                harness_commit=h2,
            )
            self.assertEqual(PINNER.main([str(t0_2), "--gates", str(gates_yaml)]), 0)
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "H3 refresh T0_2"],
                check=True,
                env=git_env_at("2026-12-08T01:05:00Z"),
            )
            h3 = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h3],
                check=True,
            )

            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "-b", "non-ascii-cand-pr", h3],
                check=True,
            )
            cand_non_ascii = sdir / "20261208T011000Z-候補α"
            write_declared_suite_run(
                repo,
                cand_non_ascii,
                "mini-local",
                commit="e" * 40,
                elf_sha="9" * 64,
                timestamp="2026-12-08T01:10:00Z",
                harness_commit=h3,
                paired_t0_dir=t0_1,
                t0_registration_commit=h1,
                register_active_t0=False,
            )
            subprocess.run(["git", "-C", str(repo), "add", "data/results"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "non-ascii candidate bound to old T0_1"],
                check=True,
                env=git_env_at("2026-12-08T01:12:00Z"),
            )
            with self.assertRaises(ValueError) as non_ascii_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    trusted_policy_ref="origin/main",
                    trusted_main_ref="origin/main",
                    run_toolkit_checks=False,
                )
            self.assertIn("active_t0_baselines", str(non_ascii_exc.exception))
            subprocess.run(["git", "-C", str(repo), "checkout", "-q", "main"], check=True)

            # 4. record_gates.py --run-dir must reject dirty or modified MEASUREMENT_HARNESS_PATHS
            # (e.g. benchmarks/scripts/pinned.sh) relative to run.yaml harness.commit!
            t0_uncollected = sdir / "20261208T020000Z"
            write_declared_suite_run(
                repo,
                t0_uncollected,
                "mini-local",
                commit=T0_SHA,
                timestamp="2026-12-08T02:00:00Z",
                harness_commit=h3,
            )
            ref_cells = json.loads((t0_uncollected / "gates.json").read_text(encoding="utf-8"))["cells"]
            ext_bin = pathlib.Path(tmp) / "ext-bin-hcheck"
            ext_bin.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(t0_uncollected / "Cargo.lock.resolved", ext_bin / "Cargo.lock.resolved")
            lock_sha = hashlib.sha256((ext_bin / "Cargo.lock.resolved").read_bytes()).hexdigest()
            fake_pb = ext_bin / "pbench"
            fake_pb.write_text(
                "#!/usr/bin/env python3\n"
                "import json, pathlib, sys\n"
                "if sys.argv[1] == 'info':\n"
                f"    print('fftw.available=true\\nfftw.f64_version=fftw-3.3.10\\nfftw.f64_sha256={'2'*64}\\n"
                f"fftw.f32_version=fftw-3.3.10-sse2-avx\\nfftw.f32_sha256={'3'*64}\\n"
                f"mpi.library_version=Open MPI v4.1.6 (synthetic)\\nmpi.library_sha256={'1'*64}\\n"
                f"pencil.commit={T0_SHA}\\npencil.dirty=false\\nbuild.profile=release\\nbuild.rustc=rustc 1.96.0 (synthetic)\\nbuild.codegen_sha256={'9'*64}')\n"
                "elif sys.argv[1] == 'gates':\n"
                "    args = sys.argv[2:]\n"
                "    reg = args[args.index('--regime') + 1]\n"
                "    out = pathlib.Path(args[args.index('--out') + 1])\n"
                f"    ac = json.loads({json.dumps(json.dumps(ref_cells))})\n"
                "    out.write_text(json.dumps({'observed_cpus': '16', 'cells': {k: v for k, v in ac.items() if k.startswith(reg + '/')}}))\n",
                encoding="utf-8",
            )
            fake_pb.chmod(0o755)
            elf_sha = hashlib.sha256(fake_pb.read_bytes()).hexdigest()
            ext_launch = ext_bin / "pbench-launch"
            ext_launch.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                'HERE="$(cd "$(dirname "$0")" && pwd)"\n'
                f'EXPECTED_ELF_SHA="{elf_sha}"\n'
                f'EXPECTED_LOCK_SHA="{lock_sha}"\n'
                'exec "$HERE/pbench" "$@"\n',
                encoding="utf-8",
            )
            ext_launch.chmod(0o755)
            lsha = hashlib.sha256(ext_launch.read_bytes()).hexdigest()
            m_uc = yaml.safe_load((t0_uncollected / "run.yaml").read_text(encoding="utf-8"))
            m_uc["binary"] = {"path": str(ext_launch), "sha256": lsha}
            (t0_uncollected / "run.yaml").write_text(
                yaml.safe_dump(m_uc, sort_keys=False), encoding="utf-8"
            )
            pols_uc = json.loads((t0_uncollected / "cpu-policies.json").read_text(encoding="utf-8"))
            for rm_p in (
                t0_uncollected / "gates.json",
                t0_uncollected / "pbench-launch",
                t0_uncollected / "Cargo.lock.resolved",
                t0_uncollected / "suite.yaml",
                *t0_uncollected.glob("gates-*.guard"),
            ):
                rm_p.unlink()

            # Dirty pinned.sh rejected!
            orig_pinned_txt = mock_pinned.read_text(encoding="utf-8")
            mock_pinned.write_text(orig_pinned_txt + "# dirty edit\n", encoding="utf-8")
            with (
                mock.patch.object(RECORDER, "collect_live_host_state", return_value=m_uc["host"]),
                mock.patch.object(RECORDER, "collect_measured_cpu_policies", return_value=pols_uc),
            ):
                with self.assertRaises(SystemExit) as dirty_h_exc:
                    RECORDER.main(
                        [
                            "mini-local",
                            "--binary",
                            str(ext_launch),
                            "--run-dir",
                            str(t0_uncollected),
                        ],
                        root_override=repo,
                    )
            self.assertIn("uncommitted modifications", str(dirty_h_exc.exception))

            # Committed edit to pinned.sh (HEAD != harness.commit across MEASUREMENT_HARNESS_PATHS) also rejected!
            subprocess.run(
                ["git", "-C", str(repo), "add", "benchmarks/scripts/pinned.sh"], check=True
            )
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "edit pinned.sh after timing"],
                check=True,
                env=git_env_at("2026-12-08T02:05:00Z"),
            )
            with (
                mock.patch.object(RECORDER, "collect_live_host_state", return_value=m_uc["host"]),
                mock.patch.object(RECORDER, "collect_measured_cpu_policies", return_value=pols_uc),
            ):
                with self.assertRaises(SystemExit) as drift_h_exc:
                    RECORDER.main(
                        [
                            "mini-local",
                            "--binary",
                            str(ext_launch),
                            "--run-dir",
                            str(t0_uncollected),
                        ],
                        root_override=repo,
                    )
            self.assertIn("measurement-affecting paths", str(drift_h_exc.exception))

            # Reset to H3, add a tracked Cargo.lock at H_lock, and verify:
            # (a) working-tree DELETION of tracked Cargo.lock (before AND during gate collection) is rejected,
            # (b) record_gates.py --run-dir WITHOUT --binary resolves binary.path from run.yaml,
            # (c) completed gates.json + leftover .record_gates.txn cleans up .record_gates.txn under lock
            #     before refusing overwrite,
            # (d) pure schema-migration PR against a pre-migration origin/main YAML passes when no evidence changed,
            #     and fails when evidence changed,
            # (e) non-ASCII T0 directory names are rejected by pin_active_t0.py,
            # (f) --trusted-main-ref rejects HEAD and origin/dev, and dev-targeted PR resolves active T0 from main!
            subprocess.run(["git", "-C", str(repo), "reset", "-q", "--hard", h3], check=True)
            (repo / "Cargo.lock").write_text("# tracked lock\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "Cargo.lock"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "track Cargo.lock"],
                check=True,
                env=git_env_at("2026-12-08T02:06:00Z"),
            )
            h_lock = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h_lock],
                check=True,
            )
            m_uc["harness"]["commit"] = h_lock
            (t0_uncollected / "run.yaml").write_text(
                yaml.safe_dump(m_uc, sort_keys=False), encoding="utf-8"
            )

            # (a1) Pre-gate deletion of tracked Cargo.lock rejected!
            (repo / "Cargo.lock").unlink()
            with (
                mock.patch.object(RECORDER, "collect_live_host_state", return_value=m_uc["host"]),
                mock.patch.object(RECORDER, "collect_measured_cpu_policies", return_value=pols_uc),
            ):
                with self.assertRaises(SystemExit) as del_pre_exc:
                    RECORDER.main(
                        ["mini-local", "--run-dir", str(t0_uncollected)],
                        root_override=repo,
                    )
            self.assertIn("Cargo.lock", str(del_pre_exc.exception))
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "--", "Cargo.lock"], check=True
            )

            # (a2) Mid-collection deletion of tracked Cargo.lock rejected in post-gate check!
            orig_pinned_body = mock_pinned.read_text(encoding="utf-8")
            # Test mid-collection deletion by having fake_pb unlink Cargo.lock during 'gates'
            orig_fake_pb_txt = fake_pb.read_text(encoding="utf-8")
            del_pb = ext_bin / "pbench-del"
            del_pb.write_text(
                orig_fake_pb_txt
                + f"\nif sys.argv[1] == 'gates':\n    pathlib.Path({str(repo / 'Cargo.lock')!r}).unlink(missing_ok=True)\n",
                encoding="utf-8",
            )
            del_pb.chmod(0o755)
            del_elf_sha = hashlib.sha256(del_pb.read_bytes()).hexdigest()
            del_bin = pathlib.Path(tmp) / "ext-bin-del"
            del_bin.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(del_pb, del_bin / "pbench")
            (del_bin / "pbench").chmod(0o755)
            shutil.copyfile(ext_bin / "Cargo.lock.resolved", del_bin / "Cargo.lock.resolved")
            del_launch = del_bin / "pbench-launch"
            del_launch.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                'HERE="$(cd "$(dirname "$0")" && pwd)"\n'
                f'EXPECTED_ELF_SHA="{del_elf_sha}"\n'
                f'EXPECTED_LOCK_SHA="{lock_sha}"\n'
                'exec "$HERE/pbench" "$@"\n',
                encoding="utf-8",
            )
            del_launch.chmod(0o755)
            del_lsha = hashlib.sha256(del_launch.read_bytes()).hexdigest()
            m_uc_del = dict(m_uc)
            m_uc_del["binary"] = {"path": str(del_launch), "sha256": del_lsha}
            (t0_uncollected / "run.yaml").write_text(
                yaml.safe_dump(m_uc_del, sort_keys=False), encoding="utf-8"
            )
            with (
                mock.patch.object(RECORDER, "collect_live_host_state", return_value=m_uc["host"]),
                mock.patch.object(RECORDER, "collect_measured_cpu_policies", return_value=pols_uc),
            ):
                with self.assertRaises(SystemExit) as del_post_exc:
                    RECORDER.main(
                        ["mini-local", "--run-dir", str(t0_uncollected)],
                        root_override=repo,
                    )
            self.assertIn("post-gate", str(del_post_exc.exception))
            self.assertIn("Cargo.lock", str(del_post_exc.exception))
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "--", "Cargo.lock"], check=True
            )

            # (b) Clean run with --run-dir OMITTING --binary resolves binary.path from run.yaml!
            (t0_uncollected / "run.yaml").write_text(
                yaml.safe_dump(m_uc, sort_keys=False), encoding="utf-8"
            )
            with (
                mock.patch.object(RECORDER, "collect_live_host_state", return_value=m_uc["host"]),
                mock.patch.object(RECORDER, "collect_measured_cpu_policies", return_value=pols_uc),
            ):
                self.assertEqual(
                    RECORDER.main(
                        ["mini-local", "--run-dir", str(t0_uncollected)],
                        root_override=repo,
                    ),
                    0,
                )
            self.assertTrue((t0_uncollected / "gates.json").is_file())

            # (c) Leftover .record_gates.txn alongside completed gates.json is recovered under lock first!
            stale_txn = t0_uncollected / ".record_gates.txn"
            st_c_pb = os.lstat(t0_uncollected / "pbench-launch")
            st_c_gj = os.lstat(t0_uncollected / "gates.json")
            stale_txn.write_text(
                "#record_gates_txn_v2\n"
                f"{int(st_c_pb.st_dev)} {int(st_c_pb.st_ino)} .tmp.pbench-launch.done1 pbench-launch\n"
                f"{int(st_c_gj.st_dev)} {int(st_c_gj.st_ino)} .tmp.gates.json.done2 gates.json\n",
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit) as ov_exc:
                RECORDER.main(
                    ["mini-local", "--run-dir", str(t0_uncollected)],
                    root_override=repo,
                )
            self.assertIn("refusing to overwrite existing", str(ov_exc.exception))
            self.assertFalse(stale_txn.exists())
            shutil.rmtree(t0_uncollected)

            # (d) Pure schema-migration PR against pre-migration origin/main YAML (lacking new required keys)
            # succeeds when no data/results or result files changed, and fails if evidence changed!
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "-b", "legacy-origin-base", h0],
                check=True,
            )
            shutil.rmtree(repo / "data", ignore_errors=True)
            legacy_yaml_doc = {
                "schema_version": 1,
                "baseline_tag": "T0",
                "baseline_commit": T0_SHA,
                "noise_disqualification": {
                    "metric": "relative_half_iqr",
                    "max_relative_half_iqr": 0.05,
                    "min_samples_per_process": 7,
                    "min_process_sets": 2,
                },
                "thresholds": {"max_median_runtime_ratio": 1.05},
            }
            gates_yaml.write_text(
                yaml.safe_dump(legacy_yaml_doc, sort_keys=False), encoding="utf-8"
            )
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "legacy origin/main schema"],
                check=True,
                env=git_env_at("2026-12-08T03:00:00Z"),
            )
            h_legacy = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h_legacy],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "-b", "schema-upgrade-pr", h_legacy],
                check=True,
            )
            setup_mini_repo(repo)
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "upgrade gate schema without runs"],
                check=True,
                env=git_env_at("2026-12-08T03:05:00Z"),
            )
            CHECKER.validate_repository_evidence(
                repo,
                gates_yaml,
                trusted_policy_ref="origin/main",
                trusted_main_ref="origin/main",
                run_toolkit_checks=False,
            )
            # Smuggling a run alongside the schema upgrade PR must fail closed!
            smuggled_t0 = sdir / "20261208T030600Z"
            write_declared_suite_run(
                repo,
                smuggled_t0,
                "mini-local",
                commit=T0_SHA,
                timestamp="2026-12-08T03:06:00Z",
                harness_commit=h_legacy,
            )
            subprocess.run(["git", "-C", str(repo), "add", "data/results"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "smuggle run in schema PR"],
                check=True,
                env=git_env_at("2026-12-08T03:07:00Z"),
            )
            with self.assertRaises(ValueError):
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    trusted_policy_ref="origin/main",
                    trusted_main_ref="origin/main",
                    run_toolkit_checks=False,
                )

            # (e) Non-ASCII T0 directory name rejected by pin_active_t0.py!
            non_ascii_t0 = sdir / "20261208T031000Z-ベース"
            write_declared_suite_run(
                repo,
                non_ascii_t0,
                "mini-local",
                commit=T0_SHA,
                timestamp="2026-12-08T03:10:00Z",
                harness_commit=h_legacy,
            )
            self.assertEqual(PINNER.main([str(non_ascii_t0), "--gates", str(gates_yaml)]), 1)

            # (f) --trusted-main-ref rejects HEAD and origin/dev, and dev-targeted PR uses main's active T0!
            subprocess.run(["git", "-C", str(repo), "checkout", "-q", "-f", "main"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h_lock],
                check=True,
            )
            for bad_mref in ("HEAD", "origin/dev", "feature/branch"):
                with self.assertRaises(ValueError):
                    CHECKER.resolve_trusted_main_ref(repo, bad_mref)
            # Simulate origin/dev lagging at h2 (where active T0 was t0_1) while origin/main is at h_lock (where active T0 is t0_2):
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/dev", h2],
                check=True,
            )
            cand_bound_old_on_dev = sdir / "20261208T021000Z"
            write_declared_suite_run(
                repo,
                cand_bound_old_on_dev,
                "mini-local",
                commit="f" * 40,
                elf_sha="7" * 64,
                timestamp="2026-12-08T02:10:00Z",
                harness_commit=h2,
                paired_t0_dir=t0_1,
                t0_registration_commit=h1,
                register_active_t0=False,
            )
            rc_dev_stale, l_dev_stale = CHECKER.evaluate(
                gates_yaml,
                t0_1,
                cand_bound_old_on_dev,
                t0_1 / "gates.json",
                cand_bound_old_on_dev / "gates.json",
                repo_root=repo,
                trusted_gates_ref="origin/dev",
                trusted_main_ref="origin/main",
                require_current_active_t0=True,
            )
            self.assertEqual(rc_dev_stale, 1, l_dev_stale)
            self.assertTrue(
                any("active_t0_baselines" in line for line in l_dev_stale), l_dev_stale
            )
            cand_bound_new_on_dev = sdir / "20261208T021500Z"
            write_declared_suite_run(
                repo,
                cand_bound_new_on_dev,
                "mini-local",
                commit="a" * 40,
                elf_sha="6" * 64,
                timestamp="2026-12-08T02:15:00Z",
                harness_commit=h3,
                paired_t0_dir=t0_2,
                t0_registration_commit=h3,
                register_active_t0=False,
            )
            rc_dev_fresh, l_dev_fresh = CHECKER.evaluate(
                gates_yaml,
                t0_2,
                cand_bound_new_on_dev,
                t0_2 / "gates.json",
                cand_bound_new_on_dev / "gates.json",
                repo_root=repo,
                trusted_gates_ref="origin/dev",
                trusted_main_ref="origin/main",
                require_current_active_t0=True,
            )
            self.assertEqual(rc_dev_fresh, 0, l_dev_fresh)

    def test_tag_shadowing_diverged_main_append_only_pairings_and_build_arg_guards(
        self,
    ) -> None:
        def git_env_at(iso_ts: str) -> dict[str, str]:
            return {
                **os.environ,
                "GIT_AUTHOR_DATE": iso_ts,
                "GIT_COMMITTER_DATE": iso_ts,
            }

        # 1. scripts/build_for_pencil_rev.sh rejects PBENCH_PAIRED_T0_RUN=. and .. before Cargo.lock/cargo build
        with tempfile.TemporaryDirectory() as btmp:
            fake_pencil = pathlib.Path(btmp) / "fake-pencil"
            fake_pencil.mkdir()
            subprocess.run(["git", "-C", str(fake_pencil), "init", "-q"], check=True)
            subprocess.run(
                ["git", "-C", str(fake_pencil), "config", "user.email", "t@example.com"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(fake_pencil), "config", "user.name", "T"],
                check=True,
            )
            (fake_pencil / "crates" / "pencil-fft").mkdir(parents=True)
            (fake_pencil / "crates" / "pencil-fft" / "Cargo.toml").write_text(
                '[package]\nname = "pencil-fft"\nversion = "0.1.0"\n',
                encoding="utf-8",
            )
            (fake_pencil / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8")
            (fake_pencil / "Cargo.lock").write_text("version = 3\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(fake_pencil), "add", "-A"], check=True)
            subprocess.run(["git", "-C", str(fake_pencil), "commit", "-q", "-m", "init"], check=True)
            for bad_t0_run in (".", "..", "a/b"):
                proc = subprocess.run(
                    [
                        str(REPO_ROOT / "scripts" / "build_for_pencil_rev.sh"),
                        str(fake_pencil),
                        str(pathlib.Path(btmp) / "out.env"),
                        "pbench-launch",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    env={
                        **os.environ,
                        "PBENCH_PAIRED_T0_RUN": bad_t0_run,
                        "PBENCH_PAIRED_T0_SHA256": "a" * 64,
                    },
                )
                self.assertNotEqual(proc.returncode, 0, bad_t0_run)
                self.assertIn("invalid PBENCH_PAIRED_T0_RUN", proc.stderr)

        # 2. Tag shadowing (refs/tags/origin/main & refs/tags/main), diverged local main,
        # and strict append-only premeasurement-pairings.jsonl enforcement
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp) / "tag-and-ledger-repo"
            gates_yaml = setup_mini_repo(repo)
            subprocess.run(["git", "-C", str(repo), "init", "-q", "-b", "main"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "config", "user.email", "t@example.com"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "config", "user.name", "T"],
                check=True,
            )
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "h0"],
                check=True,
                env=git_env_at("2026-12-07T00:00:00Z"),
            )
            h0 = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()

            sdir = repo / "data" / "results" / "xeon6226r-cpu" / "mini-local"
            t0_main = sdir / "20261207T000500Z"
            write_declared_suite_run(
                repo,
                t0_main,
                "mini-local",
                commit=T0_SHA,
                timestamp="2026-12-07T00:05:00Z",
                harness_commit=h0,
            )
            self.assertEqual(PINNER.main([str(t0_main), "--gates", str(gates_yaml)]), 0)
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "h1 register t0_main"],
                check=True,
                env=git_env_at("2026-12-07T00:06:00Z"),
            )
            h1 = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h1],
                check=True,
            )

            cand_1 = sdir / "20261207T001500Z"
            write_declared_suite_run(
                repo,
                cand_1,
                "mini-local",
                commit="c" * 40,
                elf_sha="d" * 64,
                timestamp="2026-12-07T00:15:00Z",
                harness_commit=h1,
                paired_t0_dir=t0_main,
                t0_registration_commit=h1,
                register_active_t0=False,
            )
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "h2 land cand_1"],
                check=True,
                env=git_env_at("2026-12-07T00:16:00Z"),
            )
            h2 = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h2],
                check=True,
            )

            # Create a forged side commit + tags named 'origin/main' and 'main' AND advance local refs/heads/main!
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "-b", "forged-side", h0],
                check=True,
            )
            t0_forged = sdir / "20261207T002000Z"
            write_declared_suite_run(
                repo,
                t0_forged,
                "mini-local",
                commit=T0_SHA,
                timestamp="2026-12-07T00:20:00Z",
                harness_commit=h0,
            )
            self.assertEqual(PINNER.main([str(t0_forged), "--gates", str(gates_yaml)]), 0)
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "forged T0 registration"],
                check=True,
                env=git_env_at("2026-12-07T00:21:00Z"),
            )
            h_forged = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(repo), "tag", "origin/main", h_forged],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "tag", "main", h_forged],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/heads/main", h_forged],
                check=True,
            )

            # resolve_trusted_main_ref MUST return canonical refs/remotes/origin/main (h2), ignoring tags and diverged local main!
            self.assertEqual(CHECKER.resolve_trusted_main_ref(repo, None), h2)
            self.assertEqual(CHECKER.resolve_trusted_main_ref(repo, "origin/main"), h2)
            self.assertEqual(CHECKER.resolve_trusted_main_ref(repo, "refs/remotes/origin/main"), h2)
            with self.assertRaises(ValueError):
                CHECKER.resolve_trusted_main_ref(repo, "main")
            with self.assertRaises(ValueError):
                CHECKER.resolve_trusted_main_ref(repo, "refs/heads/main")
            with self.assertRaises(ValueError):
                CHECKER.resolve_trusted_main_ref(repo, "refs/tags/origin/main")
            # load_gates_config_dict(..., trusted_gates_ref="main") MUST ALSO reject diverged local main!
            with self.assertRaises(ValueError):
                CHECKER.load_gates_config_dict(gates_yaml, repo, trusted_gates_ref="main")
            with self.assertRaises(ValueError):
                CHECKER.load_gates_config_dict(
                    gates_yaml, repo, trusted_gates_ref="refs/heads/main"
                )
            # load_gates_config_dict(..., trusted_gates_ref="origin/main") must also load h2, NOT tag origin/main!
            loaded_cfg, _ = CHECKER.load_gates_config_dict(
                gates_yaml, repo, trusted_gates_ref="origin/main"
            )
            self.assertEqual(
                loaded_cfg["active_t0_baselines"]["xeon6226r-cpu"]["mini-local"]["run"],
                t0_main.name,
            )

            # Reset local main back to h2 and test premeasurement-pairings.jsonl append-only checks in PR mode
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "-B", "ledger-tamper-pr", h2],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/heads/main", h2],
                check=True,
            )
            ledger = sdir / "premeasurement-pairings.jsonl"
            orig_ledger_bytes = ledger.read_bytes()
            orig_lines = orig_ledger_bytes.decode("utf-8").splitlines()
            self.assertEqual(len(orig_lines), 2)

            # (a) Editing a historical ledger line (even preserving valid JSON) must be rejected!
            edited_first = json.loads(orig_lines[0])
            edited_first["recorded_at"] = "2026-12-07T00:08:00Z"
            ledger.write_text(
                json.dumps(edited_first, sort_keys=True) + "\n" + orig_lines[1] + "\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "-C", str(repo), "add", str(ledger)], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "edit historical ledger line"],
                check=True,
                env=git_env_at("2026-12-07T00:25:00Z"),
            )
            with self.assertRaises(ValueError) as edit_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    trusted_policy_ref="origin/main",
                    trusted_main_ref="origin/main",
                    run_toolkit_checks=False,
                )
            self.assertIn("strictly append-only", str(edit_exc.exception))

            # (b) Appending a line that reuses a historical intent_id must be rejected!
            reused_obj = json.loads(orig_lines[0])
            ledger.write_bytes(
                orig_ledger_bytes
                + (
                    json.dumps(
                        {
                            "phase": "aborted",
                            "intent_id": reused_obj["intent_id"],
                            "aborted_at": "2026-12-07T00:26:00Z",
                        },
                        sort_keys=True,
                    )
                    + "\n"
                ).encode("utf-8")
            )
            subprocess.run(["git", "-C", str(repo), "add", str(ledger)], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "reuse historical intent_id"],
                check=True,
                env=git_env_at("2026-12-07T00:26:30Z"),
            )
            with self.assertRaises(ValueError) as reuse_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    trusted_policy_ref="origin/main",
                    trusted_main_ref="origin/main",
                    run_toolkit_checks=False,
                )
            self.assertIn("historical intent_id", str(reuse_exc.exception))

            # (c) Appending a line WITHOUT trailing LF must be rejected!
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "-B", "ledger-nolf-pr", h2],
                check=True,
            )
            nolf_line = json.dumps(
                {
                    "intent_id": "fresh_intent_no_lf",
                    "phase": "started",
                    "recorded_at": "2026-12-07T00:27:00Z",
                    "candidate_commit": "e" * 40,
                    "t0_run": t0_main.name,
                    "t0_evidence_sha256": CHECKER.compute_t0_evidence_sha256(t0_main),
                    "t0_registration_commit": h1,
                },
                sort_keys=True,
            ).encode("utf-8")
            ledger.write_bytes(orig_ledger_bytes + nolf_line)
            subprocess.run(["git", "-C", str(repo), "add", str(ledger)], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "append without trailing LF"],
                check=True,
                env=git_env_at("2026-12-07T00:27:30Z"),
            )
            with self.assertRaises(ValueError) as nolf_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    trusted_policy_ref="origin/main",
                    trusted_main_ref="origin/main",
                    run_toolkit_checks=False,
                )
            self.assertIn("trailing newline", str(nolf_exc.exception))

            # (d) Appending a completed line referencing a non-existent candidate_run must be rejected!
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "-B", "ledger-ghost-pr", h2],
                check=True,
            )
            ghost_ev_sha = CHECKER.compute_t0_evidence_sha256(t0_main)
            ghost_lines = (
                json.dumps(
                    {
                        "intent_id": "ghost_intent_1",
                        "phase": "started",
                        "recorded_at": "2026-12-07T00:28:00Z",
                        "candidate_commit": "e" * 40,
                        "t0_run": t0_main.name,
                        "t0_evidence_sha256": ghost_ev_sha,
                        "t0_registration_commit": h1,
                    },
                    sort_keys=True,
                )
                + "\n"
                + json.dumps(
                    {
                        "intent_id": "ghost_intent_1",
                        "phase": "completed",
                        "completed_at": "2026-12-07T00:28:30Z",
                        "candidate_run": "20261207T002830Z_ghost",
                        "candidate_commit": "e" * 40,
                        "binary_sha256": "9" * 64,
                        "t0_run": t0_main.name,
                        "t0_evidence_sha256": ghost_ev_sha,
                        "t0_registration_commit": h1,
                    },
                    sort_keys=True,
                )
                + "\n"
            ).encode("utf-8")
            ledger.write_bytes(orig_ledger_bytes + ghost_lines)
            subprocess.run(["git", "-C", str(repo), "add", str(ledger)], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "append ghost completed run"],
                check=True,
                env=git_env_at("2026-12-07T00:28:40Z"),
            )
            with self.assertRaises(ValueError) as ghost_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    trusted_policy_ref="origin/main",
                    trusted_main_ref="origin/main",
                    run_toolkit_checks=False,
                )
            self.assertIn("not a gate-validated candidate run directory", str(ghost_exc.exception))

            # (d2) A completed entry pointing at a T0 directory or having mismatched binary_sha256 must be rejected!
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "-B", "ledger-t0target-pr", h2],
                check=True,
            )
            t0_target_lines = (
                json.dumps(
                    {
                        "intent_id": "t0_target_intent",
                        "phase": "started",
                        "recorded_at": "2026-12-07T00:04:00Z",
                        "candidate_commit": "e" * 40,
                        "t0_run": t0_main.name,
                        "t0_evidence_sha256": ghost_ev_sha,
                        "t0_registration_commit": h1,
                    },
                    sort_keys=True,
                )
                + "\n"
                + json.dumps(
                    {
                        "intent_id": "t0_target_intent",
                        "phase": "completed",
                        "completed_at": "2026-12-07T00:05:00Z",
                        "candidate_run": t0_main.name,
                        "candidate_commit": "e" * 40,
                        "binary_sha256": "9" * 64,
                        "t0_run": t0_main.name,
                        "t0_evidence_sha256": ghost_ev_sha,
                        "t0_registration_commit": h1,
                    },
                    sort_keys=True,
                )
                + "\n"
            ).encode("utf-8")
            ledger.write_bytes(orig_ledger_bytes + t0_target_lines)
            subprocess.run(["git", "-C", str(repo), "add", str(ledger)], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "point completed row at T0 dir"],
                check=True,
                env=git_env_at("2026-12-07T00:28:50Z"),
            )
            with self.assertRaises(ValueError) as t0_tgt_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    trusted_policy_ref="origin/main",
                    trusted_main_ref="origin/main",
                    run_toolkit_checks=False,
                )
            self.assertIn("T0 baseline", str(t0_tgt_exc.exception))

            # (e) Renaming an aborted-only ledger (where git rename detection would otherwise hide deletion)
            # must be rejected in BOTH PR mode and push mode!
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "main"],
                check=True,
            )
            dist_sdir = repo / "data" / "results" / "xeon6226r-cpu" / "mini-dist"
            dist_sdir.mkdir(parents=True, exist_ok=True)
            dist_ledger = dist_sdir / "premeasurement-pairings.jsonl"
            dist_ev_sha = CHECKER.compute_t0_evidence_sha256(t0_main)
            dist_ledger.write_text(
                json.dumps(
                    {
                        "intent_id": "aborted_dist_1",
                        "phase": "started",
                        "recorded_at": "2026-12-07T00:30:00Z",
                        "candidate_commit": "a" * 40,
                        "t0_run": t0_main.name,
                        "t0_evidence_sha256": dist_ev_sha,
                        "t0_registration_commit": h1,
                    },
                    sort_keys=True,
                )
                + "\n"
                + json.dumps(
                    {
                        "intent_id": "aborted_dist_1",
                        "phase": "aborted",
                        "aborted_at": "2026-12-07T00:30:10Z",
                    },
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "-C", str(repo), "add", str(dist_ledger)], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "h3 aborted dist ledger"],
                check=True,
                env=git_env_at("2026-12-07T00:30:20Z"),
            )
            h3 = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h3],
                check=True,
            )
            CHECKER.validate_repository_evidence(repo, gates_yaml, run_toolkit_checks=False)

            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "-B", "rename-ledger-pr", h3],
                check=True,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo),
                    "mv",
                    str(dist_ledger),
                    str(dist_sdir / "archived-pairings.bak"),
                ],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "rename aborted ledger away"],
                check=True,
                env=git_env_at("2026-12-07T00:31:00Z"),
            )
            # Rejected in PR mode (--no-renames catches source path deletion)!
            with self.assertRaises(ValueError) as ren_pr_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    trusted_policy_ref="origin/main",
                    trusted_main_ref="origin/main",
                    run_toolkit_checks=False,
                )
            self.assertIn("deleted, renamed, or symlinked", str(ren_pr_exc.exception))
            # ALSO rejected in push mode (previous_tree_ref=h3 AND default HEAD~1 check)!
            with self.assertRaises(ValueError) as ren_push_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    previous_tree_ref=h3,
                    run_toolkit_checks=False,
                )
            self.assertIn("deleted, renamed, or symlinked", str(ren_push_exc.exception))
            with self.assertRaises(ValueError) as ren_h1_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    run_toolkit_checks=False,
                )
            self.assertIn("deleted, renamed, or symlinked", str(ren_h1_exc.exception))

            # (f) Replacing the ledger with a symlink to identical content must be rejected in PR & push modes!
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "-B", "symlink-ledger-pr", h3],
                check=True,
            )
            ext_ledger_copy = pathlib.Path(tmp) / "external-ledger.jsonl"
            ext_ledger_copy.write_bytes(dist_ledger.read_bytes())
            dist_ledger.unlink()
            dist_ledger.symlink_to(ext_ledger_copy)
            subprocess.run(["git", "-C", str(repo), "add", str(dist_ledger)], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "symlink ledger"],
                check=True,
                env=git_env_at("2026-12-07T00:32:00Z"),
            )
            with self.assertRaises(ValueError) as sym_pr_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    trusted_policy_ref="origin/main",
                    trusted_main_ref="origin/main",
                    run_toolkit_checks=False,
                )
            self.assertIn("symbolic link is forbidden", str(sym_pr_exc.exception))
            with self.assertRaises(ValueError) as sym_push_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    previous_tree_ref=h3,
                    run_toolkit_checks=False,
                )
            self.assertIn("symbolic link is forbidden", str(sym_push_exc.exception))

            # (g) Push mode must reject a newly pushed candidate bound to a superseded T0 (within 72h),
            # and record_run.py --disqualify-run must allow disqualifying an inconclusive attempt and publishing a clean full re-run!
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "main"],
                check=True,
            )
            t0_refreshed = sdir / "20261207T010000Z"
            write_declared_suite_run(
                repo,
                t0_refreshed,
                "mini-local",
                commit=T0_SHA,
                timestamp="2026-12-07T01:00:00Z",
                harness_commit=h3,
            )
            self.assertEqual(PINNER.main([str(t0_refreshed), "--gates", str(gates_yaml)]), 0)
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "h4 refresh active T0"],
                check=True,
                env=git_env_at("2026-12-07T01:05:00Z"),
            )
            h4 = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h4],
                check=True,
            )
            # Historical cand_1 (bound to superseded t0_main) remains valid on h4!
            CHECKER.validate_repository_evidence(
                repo, gates_yaml, previous_tree_ref=h3, run_toolkit_checks=False
            )

            # Pushing a new candidate bound to superseded t0_main (within 72h) MUST fail on push!
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "-B", "stale-push-branch", h4],
                check=True,
            )
            cand_stale_push = sdir / "20261207T011000Z"
            write_declared_suite_run(
                repo,
                cand_stale_push,
                "mini-local",
                commit="d" * 40,
                elf_sha="5" * 64,
                timestamp="2026-12-07T01:10:00Z",
                harness_commit=h4,
                paired_t0_dir=t0_main,
                t0_registration_commit=h1,
                register_active_t0=False,
            )
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "push stale T0 candidate"],
                check=True,
                env=git_env_at("2026-12-07T01:11:00Z"),
            )
            with self.assertRaises(ValueError) as push_stale_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    previous_tree_ref=h4,
                    run_toolkit_checks=False,
                )
            self.assertIn("active_t0_baselines", str(push_stale_exc.exception))

            # Disqualification recovery flow: noisy attempt -> disqualify -> clean full re-run passes PR & push!
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "-B", "disq-recovery-pr", h4],
                check=True,
            )
            shutil.copyfile(REPO_ROOT / "scripts" / "record_run.py", repo / "scripts" / "record_run.py")
            shutil.copyfile(REPO_ROOT / "scripts" / "check_t0_gates.py", repo / "scripts" / "check_t0_gates.py")
            rec_mod = load_script_module("record_run_copy", "scripts/record_run.py")
            # Refuses to disqualify already-committed historical cand_1 on main!
            self.assertEqual(
                rec_mod.disqualify_recorded_candidate_run(
                    repo, CHECKER, str(cand_1), "attempt_retroactive_delete"
                ),
                1,
            )
            self.assertTrue(cand_1.is_dir())

            cand_noisy_attempt = sdir / "20261207T012000Z"
            write_declared_suite_run(
                repo,
                cand_noisy_attempt,
                "mini-local",
                commit="f" * 40,
                elf_sha="4" * 64,
                timestamp="2026-12-07T01:20:00Z",
                harness_commit=h4,
                paired_t0_dir=t0_refreshed,
                t0_registration_commit=h4,
                register_active_t0=False,
                rustfft_samples_run0=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            )
            self.assertEqual(
                rec_mod.disqualify_recorded_candidate_run(
                    repo, CHECKER, str(cand_noisy_attempt), "inconclusive_noise"
                ),
                0,
            )
            self.assertFalse(cand_noisy_attempt.exists())

            cand_clean_rerun = sdir / "20261207T013000Z"
            write_declared_suite_run(
                repo,
                cand_clean_rerun,
                "mini-local",
                commit="f" * 40,
                elf_sha="4" * 64,
                timestamp="2026-12-07T01:30:00Z",
                harness_commit=h4,
                paired_t0_dir=t0_refreshed,
                t0_registration_commit=h4,
                register_active_t0=False,
            )
            subprocess.run(["git", "-C", str(repo), "add", "data/results"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "clean full re-run after noisy attempt"],
                check=True,
                env=git_env_at("2026-12-07T01:31:00Z"),
            )
            CHECKER.validate_repository_evidence(
                repo,
                gates_yaml,
                trusted_policy_ref="origin/main",
                trusted_main_ref="origin/main",
                run_toolkit_checks=False,
            )
            CHECKER.validate_repository_evidence(
                repo,
                gates_yaml,
                previous_tree_ref=h4,
                run_toolkit_checks=False,
            )
            h5 = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()

            # (h) Symlink passed to --disqualify-run must be rejected WITHOUT deleting target!
            sym_alias = pathlib.Path(tmp) / "sym-to-cand"
            sym_alias.symlink_to(cand_clean_rerun)
            self.assertEqual(
                rec_mod.disqualify_recorded_candidate_run(
                    repo, CHECKER, str(sym_alias), "symlink_attack"
                ),
                1,
            )
            self.assertTrue(cand_clean_rerun.is_dir())
            sym_alias.unlink()

            # (i) Disqualifying an unmerged branch-committed candidate in a subsequent commit (h5 -> h6)
            # AND closing an open started intent across commits must BOTH succeed!
            open_ev_sha = CHECKER.compute_t0_evidence_sha256(t0_refreshed)
            with (sdir / "premeasurement-pairings.jsonl").open("a", encoding="utf-8") as lf:
                lf.write(
                    json.dumps(
                        {
                            "intent_id": "cross_commit_open_1",
                            "phase": "started",
                            "recorded_at": "2026-12-07T01:35:00Z",
                            "candidate_commit": "a" * 40,
                            "t0_run": t0_refreshed.name,
                            "t0_evidence_sha256": open_ev_sha,
                            "t0_registration_commit": h4,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
            subprocess.run(["git", "-C", str(repo), "add", "data/results"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "commit open started intent"],
                check=True,
                env=git_env_at("2026-12-07T01:35:30Z"),
            )
            h_open = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()

            with (sdir / "premeasurement-pairings.jsonl").open("a", encoding="utf-8") as lf:
                lf.write(
                    json.dumps(
                        {
                            "intent_id": "cross_commit_open_1",
                            "phase": "aborted",
                            "aborted_at": "2026-12-07T01:36:00Z",
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
            self.assertEqual(
                rec_mod.disqualify_recorded_candidate_run(
                    repo, CHECKER, str(cand_clean_rerun), "superseded_on_dev_branch"
                ),
                0,
            )
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "close open intent and disqualify unmerged run"],
                check=True,
                env=git_env_at("2026-12-07T01:37:00Z"),
            )
            CHECKER.validate_repository_evidence(
                repo,
                gates_yaml,
                previous_tree_ref=h_open,
                run_toolkit_checks=False,
            )
            CHECKER.validate_repository_evidence(
                repo,
                gates_yaml,
                trusted_policy_ref="origin/main",
                trusted_main_ref="origin/main",
                run_toolkit_checks=False,
            )

            # (j) Pushing a candidate while simultaneously loosening thresholds in t0-gates.yaml MUST fail on push!
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "-B", "push-policy-tamper", h4],
                check=True,
            )
            cand_tamper_push = sdir / "20261207T014000Z"
            write_declared_suite_run(
                repo,
                cand_tamper_push,
                "mini-local",
                commit="e" * 40,
                elf_sha="3" * 64,
                timestamp="2026-12-07T01:40:00Z",
                harness_commit=h4,
                paired_t0_dir=t0_refreshed,
                t0_registration_commit=h4,
                register_active_t0=False,
                rustfft_samples_run0=[0.50] * 7,
                rustfft_samples_run1=[0.50] * 7,
            )
            tamper_g = yaml.safe_load(gates_yaml.read_text(encoding="utf-8"))
            tamper_g["thresholds"]["max_median_runtime_ratio"] = 10.0
            gates_yaml.write_text(yaml.safe_dump(tamper_g, sort_keys=False), encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "loosen threshold and push slow candidate"],
                check=True,
                env=git_env_at("2026-12-07T01:41:00Z"),
            )
            with self.assertRaises(ValueError) as push_pol_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    previous_tree_ref=h4,
                    run_toolkit_checks=False,
                )
            self.assertIn("thresholds", str(push_pol_exc.exception))

            # (k) Git index mode 120000 under data/notes (even without filesystem symlink, core.symlinks=false) MUST fail!
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "-B", "git-mode-120000", h4],
                check=True,
            )
            blob_sha = subprocess.run(
                ["git", "-C", str(repo), "hash-object", "-w", "--stdin"],
                input=b"/etc/passwd",
                capture_output=True,
                check=True,
            ).stdout.decode("ascii").strip()
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo),
                    "update-index",
                    "--add",
                    "--cacheinfo",
                    f"120000,{blob_sha},data/notes",
                ],
                check=True,
            )
            with self.assertRaises(ValueError) as mode_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    previous_tree_ref=h4,
                    run_toolkit_checks=False,
                )
            self.assertIn("mode 120000", str(mode_exc.exception))

            # (k2) Git index mode 120000 anywhere under benchmarks/ (e.g. benchmarks/notes) MUST ALSO fail!
            subprocess.run(
                ["git", "-C", str(repo), "reset", "-q", "HEAD"],
                check=True,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo),
                    "update-index",
                    "--add",
                    "--cacheinfo",
                    f"120000,{blob_sha},benchmarks/notes",
                ],
                check=True,
            )
            with self.assertRaises(ValueError) as bmode_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    previous_tree_ref=h4,
                    run_toolkit_checks=False,
                )
            self.assertIn("mode 120000", str(bmode_exc.exception))
            subprocess.run(["git", "-C", str(repo), "reset", "-q", "HEAD"], check=True)

            # (l) '--disqualify-run' must reject '..' traversal BEFORE abspath collapses symlink/..!
            self.assertEqual(
                rec_mod.disqualify_recorded_candidate_run(
                    repo,
                    CHECKER,
                    f"data/results/xeon6226r-cpu/mini-local/../mini-local/{cand_1.name}",
                    "dotdot_traversal",
                ),
                1,
            )

            # (m) Editing gates.json (e.g. first_exec_ms) of an already-committed main run (cand_1)
            # without touching the ledger MUST fail in BOTH PR mode and push-to-main mode!
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "-B", "mutate-main-run", h4],
                check=True,
            )
            c1_gpath = cand_1 / "gates.json"
            c1_gdoc = json.loads(c1_gpath.read_text(encoding="utf-8"))
            for cm in c1_gdoc["cells"].values():
                cm["first_exec_ms"] = 9.999
                break
            c1_gpath.write_text(json.dumps(c1_gdoc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", str(c1_gpath)], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "edit committed main gates.json"],
                check=True,
                env=git_env_at("2026-12-07T01:45:00Z"),
            )
            h_mut = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            with self.assertRaises(ValueError) as mut_pr_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    trusted_policy_ref="origin/main",
                    trusted_main_ref="origin/main",
                    run_toolkit_checks=False,
                )
            self.assertIn("immutable", str(mut_pr_exc.exception))
            # Even if pushed directly to main (so origin/main & main == h_mut, before == h4), MUST fail!
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/heads/main", h_mut],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h_mut],
                check=True,
            )
            with self.assertRaises(ValueError) as mut_push_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    previous_tree_ref=h4,
                    run_toolkit_checks=False,
                )
            self.assertIn("immutable", str(mut_push_exc.exception))

            # (n) Pushing to main (where origin/main == post-push HEAD!) with a disqualified row + deleting
            # a main-committed run (cand_1) MUST ALSO fail closed against prior main (h4)!
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/heads/main", h4],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h4],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "-q", "-B", "delete-main-run", h4],
                check=True,
            )
            c1_rows = [
                json.loads(ln)
                for ln in (sdir / "premeasurement-pairings.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            c1_iid = next(
                r["intent_id"]
                for r in c1_rows
                if r.get("phase") == "completed" and r.get("candidate_run") == cand_1.name
            )
            shutil.rmtree(cand_1)
            with (sdir / "premeasurement-pairings.jsonl").open("a", encoding="utf-8") as lf:
                lf.write(
                    json.dumps(
                        {
                            "intent_id": c1_iid,
                            "phase": "disqualified",
                            "disqualified_at": "2026-12-07T01:50:00Z",
                            "candidate_run": cand_1.name,
                            "reason": "forged_main_push_disqualify",
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "forged main push deleting cand_1"],
                check=True,
                env=git_env_at("2026-12-07T01:50:30Z"),
            )
            h_del_main = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/heads/main", h_del_main],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h_del_main],
                check=True,
            )
            with self.assertRaises(ValueError) as del_main_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    previous_tree_ref=h4,
                    run_toolkit_checks=False,
                )
            self.assertIn("may not be deleted", str(del_main_exc.exception))

            # (o) verify_live_gates_pair._declared_local_cell_keys_from_suite matches real pencil-local.yaml (176)
            # and record_run.parse_candidate_run_params parses '--label foo PROFILE SUITE' in any position!
            live_v = load_script_module(
                "verify_live_gates_pair_decl", "scripts/verify_live_gates_pair.py"
            )
            req_lkeys = live_v._declared_local_cell_keys_from_suite(
                REPO_ROOT / "benchmarks" / "suites" / "pencil-local.yaml"
            )
            self.assertEqual(len(req_lkeys), 176)
            parsed_lbl = rec_mod.parse_candidate_run_params(
                REPO_ROOT, ["--label", "smoke1", "xeon6226r-cpu", "pencil-local", "--no-publish"]
            )
            self.assertEqual(parsed_lbl.profile, "xeon6226r-cpu")
            self.assertEqual(parsed_lbl.suite_id, "pencil-local")
            self.assertEqual(parsed_lbl.label, "smoke1")

            # (p) If origin/main advances with a newer run AFTER a PR's merge commit was created from h4,
            # validating the PR against pr_base_sha=h4 and trusted_main_ref="origin/main" must NOT falsely
            # accuse the PR of deleting the newer main run!
            subprocess.run(["git", "-C", str(repo), "update-ref", "refs/heads/main", h4], check=True)
            subprocess.run(["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h4], check=True)
            subprocess.run(["git", "-C", str(repo), "checkout", "-q", "-B", "open-pr-branch", h4], check=True)
            cand_on_pr = sdir / "20261207T020000Z"
            write_declared_suite_run(
                repo,
                cand_on_pr,
                "mini-local",
                commit="a" * 40,
                elf_sha="2" * 64,
                timestamp="2026-12-07T02:00:00Z",
                harness_commit=h4,
                paired_t0_dir=t0_refreshed,
                t0_registration_commit=h4,
                register_active_t0=False,
            )
            subprocess.run(["git", "-C", str(repo), "add", "data/results"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "PR candidate on h4"],
                check=True,
                env=git_env_at("2026-12-07T02:01:00Z"),
            )
            h_pr_head = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            # Advance main concurrently with another candidate run on h4 -> h_main_next:
            subprocess.run(["git", "-C", str(repo), "checkout", "-q", "main"], check=True)
            cand_later_main = sdir / "20261207T020500Z"
            write_declared_suite_run(
                repo,
                cand_later_main,
                "mini-local",
                commit="b" * 40,
                elf_sha="1" * 64,
                timestamp="2026-12-07T02:05:00Z",
                harness_commit=h4,
                paired_t0_dir=t0_refreshed,
                t0_registration_commit=h4,
                register_active_t0=False,
            )
            subprocess.run(["git", "-C", str(repo), "add", "data/results"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "concurrent main run"],
                check=True,
                env=git_env_at("2026-12-07T02:06:00Z"),
            )
            h_main_next = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h_main_next],
                check=True,
            )
            subprocess.run(["git", "-C", str(repo), "checkout", "-q", h_pr_head], check=True)
            CHECKER.validate_repository_evidence(
                repo,
                gates_yaml,
                trusted_policy_ref=h4,
                trusted_main_ref="refs/remotes/origin/main",
                run_toolkit_checks=False,
            )

            # (q) Even if a pre-dated T0 refresh commit (committer date BEFORE the PR event!) is later
            # fast-forward merged onto origin/main AFTER the PR was opened, CI's select_pr_pinned_main_ref()
            # selects the exact same DAG-invariant main commit (h4) for BOTH main-targeted and dev-targeted PRs!
            subprocess.run(["git", "-C", str(repo), "checkout", "-q", "main"], check=True)
            t0_refreshed_2 = sdir / "20261207T015500Z"
            write_declared_suite_run(
                repo,
                t0_refreshed_2,
                "mini-local",
                commit=T0_SHA,
                timestamp="2026-12-07T01:55:00Z",
                harness_commit=h4,
            )
            self.assertEqual(PINNER.main([str(t0_refreshed_2), "--gates", str(gates_yaml)]), 0)
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            # Committer timestamp (01:58Z) is EARLIER than PR commit h_pr_head (02:01Z), simulating a
            # pre-created T0 refresh branch that gets fast-forward landed onto main AFTER the PR opened!
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "predated fast-forward main T0 refresh 2"],
                check=True,
                env=git_env_at("2026-12-07T01:58:00Z"),
            )
            h_main_t0_2 = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/dev", h4],
                check=True,
            )
            # Before fast-forwarding origin/main (still at h_main_next), record CI selection for dev PR:
            subprocess.run(["git", "-C", str(repo), "checkout", "-q", h_pr_head], check=True)
            sel_dev_before_ff = CHECKER.select_pr_pinned_main_ref(
                repo,
                base_ref="dev",
                pr_base_sha=h4,
                pr_head_sha=h_pr_head,
                trusted_main_ref="refs/remotes/origin/main",
            )
            self.assertEqual(sel_dev_before_ff, h4)
            # Now fast-forward origin/main to h_main_t0_2 and re-run CI selection on the unchanged PR:
            subprocess.run(
                ["git", "-C", str(repo), "update-ref", "refs/remotes/origin/main", h_main_t0_2],
                check=True,
            )
            sel_main_after_ff = CHECKER.select_pr_pinned_main_ref(
                repo,
                base_ref="main",
                pr_base_sha=h4,
                pr_head_sha=h_pr_head,
                trusted_main_ref="refs/remotes/origin/main",
            )
            sel_dev_after_ff = CHECKER.select_pr_pinned_main_ref(
                repo,
                base_ref="dev",
                pr_base_sha=h4,
                pr_head_sha=h_pr_head,
                trusted_main_ref="refs/remotes/origin/main",
            )
            self.assertEqual(sel_main_after_ff, h4)
            self.assertEqual(sel_dev_after_ff, h4)
            for bad_bsha, bad_hsha in (
                ("", h_pr_head),
                ("refs/remotes/origin/dev", h_pr_head),
                (h4, ""),
                (h4, "HEAD"),
            ):
                with self.assertRaises(ValueError):
                    CHECKER.select_pr_pinned_main_ref(
                        repo,
                        base_ref="dev",
                        pr_base_sha=bad_bsha,
                        pr_head_sha=bad_hsha,
                        trusted_main_ref="refs/remotes/origin/main",
                    )
            CHECKER.validate_repository_evidence(
                repo,
                gates_yaml,
                trusted_policy_ref=h4,
                trusted_main_ref="refs/remotes/origin/main",
                trusted_active_t0_ref=sel_main_after_ff,
                run_toolkit_checks=False,
            )
            CHECKER.validate_repository_evidence(
                repo,
                gates_yaml,
                trusted_policy_ref=h4,
                trusted_main_ref="refs/remotes/origin/main",
                trusted_active_t0_ref=sel_dev_after_ff,
                run_toolkit_checks=False,
            )
            # Non-main commit (e.g. h_pr_head) is rejected as trusted_active_t0_ref:
            with self.assertRaises(ValueError) as bad_act_ref_exc:
                CHECKER.validate_repository_evidence(
                    repo,
                    gates_yaml,
                    trusted_policy_ref="refs/remotes/origin/dev",
                    trusted_main_ref="refs/remotes/origin/main",
                    trusted_active_t0_ref=h_pr_head,
                    run_toolkit_checks=False,
                )
            self.assertIn("first-parent lineage", str(bad_act_ref_exc.exception))

            # (r) Unified gate lock across --run-dir, --out <dir>/gates.json, and --disqualify-run:
            # holding the per-run gate lock blocks --disqualify-run cleanly without deleting cand_on_pr,
            # and after disqualification neither standalone --out nor --run-dir recreates cand_on_pr!
            l_dir = RECORDER.fixed_gate_lock_path(repo, cand_on_pr)
            l_out = RECORDER.fixed_gate_lock_path(repo, cand_on_pr / "gates.json")
            l_disq = rec_mod.fixed_gate_lock_path(repo, cand_on_pr / "gates.json")
            self.assertEqual(l_dir, l_out)
            self.assertEqual(l_out, l_disq)
            held_gfd = RECORDER.acquire_gate_lock(l_out, None)
            try:
                self.assertEqual(
                    rec_mod.disqualify_recorded_candidate_run(
                        repo, CHECKER, str(cand_on_pr), "concurrent_gate_collection"
                    ),
                    1,
                )
                self.assertTrue(cand_on_pr.is_dir())
            finally:
                RECORDER.release_gate_lock(held_gfd)
            self.assertEqual(
                rec_mod.disqualify_recorded_candidate_run(
                    repo, CHECKER, str(cand_on_pr), "noise_disqualified_after_gate_unlock"
                ),
                0,
            )
            self.assertFalse(cand_on_pr.exists())
            with self.assertRaises(SystemExit) as resurrect_exc:
                RECORDER.main(
                    [
                        "mini-local",
                        "--unpinned",
                        "--binary",
                        str(t0_refreshed / "pbench-launch"),
                        "--out",
                        str(cand_on_pr / "gates.json"),
                    ],
                    root_override=repo,
                )
            self.assertIn("refusing standalone --out under data/results/", str(resurrect_exc.exception))
            self.assertFalse(cand_on_pr.exists())
            # Also verify standalone --out on an EXISTING data/results run dir rejects BEFORE touching WAL,
            # and symlink + '..' resolves kernel-first identically for lock key and output path!
            t0_existing_wal = t0_refreshed / ".record_gates.txn"
            t0_existing_wal.write_text("#record_gates_txn_v2\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as existing_out_exc:
                RECORDER.main(
                    [
                        "mini-local",
                        "--unpinned",
                        "--binary",
                        str(t0_refreshed / "pbench-launch"),
                        "--out",
                        str(t0_refreshed / "gates.json"),
                    ],
                    root_override=repo,
                )
            self.assertIn("refusing standalone --out under data/results/", str(existing_out_exc.exception))
            self.assertTrue(t0_existing_wal.is_file())
            t0_existing_wal.unlink()

            sym_parent = pathlib.Path(tmp) / "sym-real" / "deep"
            sym_parent.mkdir(parents=True, exist_ok=True)
            sym_link = pathlib.Path(tmp) / "sym-hop"
            os.symlink(sym_parent, sym_link)
            self.assertEqual(
                RECORDER.fixed_gate_lock_path(repo, sym_link / ".." / "gates.json"),
                RECORDER.fixed_gate_lock_path(repo, sym_parent.parent / "gates.json"),
            )
            # Dangling symlink at data/results/<prof>/<suite>/<run>/gates.json -> external uncreated path
            # MUST be rejected by standalone --out before writing target or touching WAL!
            dangling_dir = sdir / "20261207T021900Z"
            dangling_dir.mkdir(parents=True, exist_ok=True)
            ext_dangling_target = pathlib.Path(tmp) / "dangling-outside-gates.json"
            os.symlink(ext_dangling_target, dangling_dir / "gates.json")
            with self.assertRaises(SystemExit) as dang_exc:
                RECORDER.main(
                    [
                        "mini-local",
                        "--unpinned",
                        "--binary",
                        str(t0_refreshed / "pbench-launch"),
                        "--out",
                        str(dangling_dir / "gates.json"),
                    ],
                    root_override=repo,
                )
            self.assertIn("symbolic link", str(dang_exc.exception))
            self.assertFalse(ext_dangling_target.exists())
            shutil.rmtree(dangling_dir)

            # Multi-hop symlink chain: external alias -> symlink inside data/results/ -> external dir
            # MUST record BOTH the intermediate forbidden symlink and data/results traversal, refusing before WAL!
            from unittest import mock

            hop_ext_dest = pathlib.Path(tmp) / "hop-ext-dest"
            hop_ext_dest.mkdir(parents=True, exist_ok=True)
            (hop_ext_dest / ".record_gates.txn").write_text("#record_gates_txn_v2\n", encoding="utf-8")
            hop_in_data = sdir / "20261207T021930Z-hop"
            os.symlink(hop_ext_dest, hop_in_data)
            hop_ext_alias = pathlib.Path(tmp) / "hop-ext-alias"
            os.symlink(hop_in_data, hop_ext_alias)
            with self.assertRaises(SystemExit) as hop_exc:
                RECORDER.main(
                    [
                        "mini-local",
                        "--unpinned",
                        "--binary",
                        str(t0_refreshed / "pbench-launch"),
                        "--out",
                        str(hop_ext_alias / "gates.json"),
                    ],
                    root_override=repo,
                )
            self.assertIn("symbolic link", str(hop_exc.exception))
            self.assertTrue((hop_ext_dest / ".record_gates.txn").is_file())
            hop_ext_alias.unlink()
            hop_in_data.unlink()

            # Post-lock TOCTOU swap: if --run-dir is replaced with a symlink during acquire_gate_lock,
            # main() re-inspects under lock and refuses before touching the swapped target's WAL!
            swap_orig_dir = pathlib.Path(tmp) / "swap-orig-rdir"
            swap_orig_dir.mkdir(parents=True, exist_ok=True)
            swap_new_target = pathlib.Path(tmp) / "swap-new-rdir"
            swap_new_target.mkdir(parents=True, exist_ok=True)
            (swap_new_target / "run.yaml").write_text("suite_id: mini-local\n", encoding="utf-8")
            (swap_new_target / ".record_gates.txn").write_text("#record_gates_txn_v2\n", encoding="utf-8")
            orig_acq_glock = RECORDER.acquire_gate_lock

            def swap_run_dir_during_lock(lpath: pathlib.Path, rdir: pathlib.Path | None) -> int:
                fd_val = orig_acq_glock(lpath, rdir)
                if swap_orig_dir.is_dir() and not os.path.islink(swap_orig_dir):
                    shutil.rmtree(swap_orig_dir)
                    os.symlink(swap_new_target, swap_orig_dir)
                return fd_val

            with mock.patch.object(RECORDER, "acquire_gate_lock", side_effect=swap_run_dir_during_lock):
                with self.assertRaises(SystemExit) as swap_exc:
                    RECORDER.main(
                        [
                            "mini-local",
                            "--binary",
                            str(t0_refreshed / "pbench-launch"),
                            "--run-dir",
                            str(swap_orig_dir),
                        ],
                        root_override=repo,
                    )
            self.assertIn("symbolic link", str(swap_exc.exception))
            self.assertTrue((swap_new_target / ".record_gates.txn").is_file())
            swap_orig_dir.unlink()

            # Pre-commit TOCTOU swap: if standalone --out parent directory is replaced by a symlink
            # pointing into data/results/ WHILE gates are running, pre_commit_check & pinned_dir_fd
            # reject before commit and write ZERO files into data/results/!
            mid_gate_out_dir = pathlib.Path(tmp) / "mid-gate-standalone-out"
            mid_gate_out_dir.mkdir(parents=True, exist_ok=True)
            uncollected_data_run = sdir / "20261207T021945Z-uncollected"
            uncollected_data_run.mkdir(parents=True, exist_ok=True)
            (uncollected_data_run / "run.yaml").write_text("suite_id: mini-local\n", encoding="utf-8")
            fake_mid_bin_dir = pathlib.Path(tmp) / "fake-mid-bin"
            fake_mid_bin_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(t0_refreshed / "Cargo.lock.resolved", fake_mid_bin_dir / "Cargo.lock.resolved")
            mid_lock_sha = hashlib.sha256(
                (fake_mid_bin_dir / "Cargo.lock.resolved").read_bytes()
            ).hexdigest()
            fake_mid_elf = fake_mid_bin_dir / "pbench"
            fake_mid_elf.write_text(
                "#!/usr/bin/env python3\n"
                "import json, pathlib, sys\n"
                "if sys.argv[1] == 'info':\n"
                f"    print('pencil.commit={T0_SHA}')\n"
                "    print('pencil.dirty=false')\n"
                "    print('build.profile=release')\n"
                "    print('build.rustc=rustc 1.96.0')\n"
                f"    print('build.codegen_sha256={'9'*64}')\n"
                "    print('mpi.library_version=Open MPI v4')\n"
                f"    print('mpi.library_sha256={'a'*64}')\n"
                "    print('fftw.available=true')\n"
                "    print('fftw.f64_version=fftw-3.3.10')\n"
                f"    print('fftw.f64_sha256={'b'*64}')\n"
                "    print('fftw.f32_version=fftw-3.3.10')\n"
                f"    print('fftw.f32_sha256={'c'*64}')\n"
                "elif sys.argv[1] == 'gates':\n"
                "    out = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\n"
                f"    out.write_text(json.dumps({{'library_commit': '{T0_SHA}', 'library_dirty': False, 'observed_cpus': '0', 'cells': {{}}}}))\n",
                encoding="utf-8",
            )
            fake_mid_elf.chmod(0o755)
            mid_elf_sha = hashlib.sha256(fake_mid_elf.read_bytes()).hexdigest()
            fake_mid_launch = fake_mid_bin_dir / "pbench-launch"
            fake_mid_launch.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                f'EXPECTED_ELF_SHA="{mid_elf_sha}"\n'
                f'EXPECTED_LOCK_SHA="{mid_lock_sha}"\n'
                'exec "$(dirname "$0")/pbench" "$@"\n',
                encoding="utf-8",
            )
            fake_mid_launch.chmod(0o755)
            orig_collect_host = RECORDER.collect_live_host_state
            call_count_host = 0

            def swap_parent_on_post_gate_host(*a: object, **kw: object) -> dict:
                nonlocal call_count_host
                call_count_host += 1
                if call_count_host >= 2 and mid_gate_out_dir.is_dir() and not os.path.islink(mid_gate_out_dir):
                    shutil.rmtree(mid_gate_out_dir)
                    os.symlink(uncollected_data_run, mid_gate_out_dir)
                return orig_collect_host(*a, **kw)

            with mock.patch.object(RECORDER, "collect_live_host_state", side_effect=swap_parent_on_post_gate_host):
                with self.assertRaises(SystemExit) as mid_swap_exc:
                    RECORDER.main(
                        [
                            "mini-local",
                            "--unpinned",
                            "--binary",
                            str(fake_mid_launch),
                            "--out",
                            str(mid_gate_out_dir / "gates.json"),
                        ],
                        root_override=repo,
                    )
            self.assertIn("pre-commit", str(mid_swap_exc.exception))
            self.assertFalse((uncollected_data_run / "gates.json").exists())
            mid_gate_out_dir.unlink()
            shutil.rmtree(uncollected_data_run)

            # Staged .tmp.* swap protection: if a staged temp file is replaced by a symlink before
            # _link_staged_temp_file runs, commit_new_files_transaction rejects without publishing it!
            tmp_swap_dir = pathlib.Path(tmp) / "staged-tmp-swap"
            tmp_swap_dir.mkdir(parents=True, exist_ok=True)
            secret_target = pathlib.Path(tmp) / "secret-external-target.txt"
            secret_target.write_text("do-not-link\n", encoding="utf-8")
            orig_stage_fn = RECORDER._stage_temp_file_keep_fd

            def stage_then_swap_to_symlink(
                dest: pathlib.Path, data: bytes, mode: int = 0o644, **kw: object
            ) -> tuple[pathlib.Path, int, int, int]:
                tp, sdev, sino, cfd = orig_stage_fn(dest, data, mode, **kw)
                if dest.name == "gates.json":
                    tp.unlink()
                    os.symlink(secret_target, tp)
                return tp, sdev, sino, cfd

            with mock.patch.object(RECORDER, "_stage_temp_file_keep_fd", side_effect=stage_then_swap_to_symlink):
                with self.assertRaises(RuntimeError) as tmp_swap_exc:
                    RECORDER.commit_new_files_transaction(
                        [
                            (tmp_swap_dir / "pbench-launch", b"ok\n", 0o755),
                            (tmp_swap_dir / "gates.json", b"{}\n", 0o644),
                        ],
                        txn_dir=tmp_swap_dir,
                    )
            self.assertIn("replaced or altered before link", str(tmp_swap_exc.exception))
            self.assertFalse((tmp_swap_dir / "pbench-launch").exists())
            self.assertFalse((tmp_swap_dir / "gates.json").exists())
            self.assertTrue(os.path.islink(sorted(tmp_swap_dir.glob(".tmp.gates.json.*"))[0]))
            shutil.rmtree(tmp_swap_dir)

            # (s) WAL inode ownership:
            # 1. Malformed name-only .record_gates.txn refuses unverified unlinks!
            # 2. If destination collision occurs on f2 AND rollback unlink fails on f1,
            #    .record_gates.txn is retained, and subsequent recovery deletes ONLY transaction-owned f1
            #    while preserving BOTH the colliding writer's f2 AND an unowned .tmp.* file!
            wal_dir = pathlib.Path(tmp) / "wal-inode-collision"
            wal_dir.mkdir(parents=True, exist_ok=True)
            wf1 = wal_dir / "pbench-launch"
            wf2 = wal_dir / "Cargo.lock.resolved"
            wf3 = wal_dir / "gates.json"
            unowned_tmp = wal_dir / ".tmp.Cargo.lock.resolved.otherwriter"
            unowned_tmp.write_bytes(b"other-writer-staging\n")

            wf2.write_bytes(b"preexisting-before-bad-wal\n")
            (wal_dir / ".record_gates.txn").write_text("Cargo.lock.resolved\ngates.json\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as no_hdr_wal_exc:
                RECORDER.recover_uncommitted_gate_txn(wal_dir)
            self.assertIn("missing or unrecognized gate WAL header", str(no_hdr_wal_exc.exception))
            self.assertTrue(wf2.is_file())
            (wal_dir / ".record_gates.txn").write_text(
                "#record_gates_txn_v3\nCargo.lock.resolved\ngates.json\n",
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit) as bad_wal_exc:
                RECORDER.recover_uncommitted_gate_txn(wal_dir)
            self.assertIn("malformed gate WAL entry", str(bad_wal_exc.exception))
            self.assertTrue(wf2.is_file())
            (wal_dir / ".record_gates.txn").write_bytes(b"1 2 .tmp.Cargo.lock.resolved.\xff Cargo.lock.resolved\n")
            with self.assertRaises(SystemExit) as bad_utf8_exc:
                RECORDER.recover_uncommitted_gate_txn(wal_dir)
            self.assertIn("invalid UTF-8 gate WAL", str(bad_utf8_exc.exception))
            self.assertTrue(wf2.is_file())
            wf2.unlink()
            (wal_dir / ".record_gates.txn").unlink()

            orig_os_link = os.link
            orig_os_unlink_wal = os.unlink
            injected_collision = False

            def link_inject_f2_collision(src: object, dst: object, *a: object, **kw: object) -> None:
                nonlocal injected_collision
                if pathlib.Path(str(dst)).name == wf2.name and not injected_collision:
                    injected_collision = True
                    wf2.write_bytes(b"other-writer-artifact\n")
                orig_os_link(src, dst, *a, **kw)  # type: ignore[arg-type]

            def fail_wf1_rollback_unlink(p: object, *a: object, **kw: object) -> None:
                if pathlib.Path(str(p)).name == wf1.name:
                    raise PermissionError("simulated EACCES during wf1 rollback")
                orig_os_unlink_wal(p, *a, **kw)  # type: ignore[arg-type]

            with (
                mock.patch("os.link", side_effect=link_inject_f2_collision),
                mock.patch("os.unlink", side_effect=fail_wf1_rollback_unlink),
            ):
                with self.assertRaises(SystemExit) as col_exc:
                    RECORDER.commit_new_files_transaction(
                        [
                            (wf1, b"our-partial-launcher\n", 0o755),
                            (wf2, b"our-staged-lock\n", 0o644),
                            (wf3, b"{}\n", 0o644),
                        ],
                        txn_dir=wal_dir,
                    )
            self.assertIn("refusing to overwrite existing artifact", str(col_exc.exception))
            self.assertTrue(wf1.is_file())
            self.assertTrue(wf2.is_file())
            self.assertEqual(wf2.read_bytes(), b"other-writer-artifact\n")
            self.assertTrue(unowned_tmp.is_file())
            self.assertTrue((wal_dir / ".record_gates.txn").is_file())
            other_f2_ino = os.lstat(wf2).st_ino
            other_tmp_ino = os.lstat(unowned_tmp).st_ino

            # If recovery itself fails to unlink wf1, recover_uncommitted_gate_txn & commit_new_files_transaction
            # BOTH fail closed without truncating .record_gates.txn!
            saved_txn_bytes = (wal_dir / ".record_gates.txn").read_bytes()
            with mock.patch("os.unlink", side_effect=fail_wf1_rollback_unlink):
                with self.assertRaises(SystemExit) as inc_rec_exc:
                    RECORDER.commit_new_files_transaction(
                        [(wal_dir / "suite.yaml", b"s: 1\n", 0o644)],
                        txn_dir=wal_dir,
                    )
            self.assertIn("incomplete recovery", str(inc_rec_exc.exception))
            self.assertEqual((wal_dir / ".record_gates.txn").read_bytes(), saved_txn_bytes)
            # Also if O_EXCL directly hits FileExistsError (e.g. concurrent WAL appeared after pre-check),
            # commit_new_files_transaction MUST NOT unlink the preexisting WAL that it did not create!
            with mock.patch.object(RECORDER, "recover_uncommitted_gate_txn", return_value=None):
                with self.assertRaises(SystemExit) as oexcl_exc:
                    RECORDER.commit_new_files_transaction(
                        [(wal_dir / "suite.yaml", b"s: 1\n", 0o644)],
                        txn_dir=wal_dir,
                    )
            self.assertIn("refusing to overwrite unrecovered gate WAL", str(oexcl_exc.exception))
            self.assertEqual((wal_dir / ".record_gates.txn").read_bytes(), saved_txn_bytes)

            wlock = RECORDER.fixed_gate_lock_path(pathlib.Path(tmp), wal_dir)
            wfd = RECORDER.acquire_gate_lock(wlock, wal_dir)
            try:
                self.assertFalse(wf1.exists())
                self.assertTrue(wf2.is_file())
                self.assertEqual(wf2.read_bytes(), b"other-writer-artifact\n")
                self.assertEqual(os.lstat(wf2).st_ino, other_f2_ino)
                self.assertTrue(unowned_tmp.is_file())
                self.assertEqual(os.lstat(unowned_tmp).st_ino, other_tmp_ino)
                self.assertFalse((wal_dir / ".record_gates.txn").exists())
            finally:
                RECORDER.release_gate_lock(wfd)

            # (t) record_run.py child-subprocess isolation, same-name collision rejection, exact cleanup,
            # and reproducible sys.argv recording (no '-c' or temp marker path leaked into run.yaml!):
            same_name_existing = sdir / "20261207T022001Z"
            same_name_existing.mkdir(parents=True, exist_ok=True)
            (same_name_existing / "partial-note.txt").write_text("external-same-name\n", encoding="utf-8")
            fake_pkg_root = pathlib.Path(tmp) / "fake_toolkit_pkg"
            (fake_pkg_root / "campaign_toolkit").mkdir(parents=True, exist_ok=True)
            (fake_pkg_root / "campaign_toolkit" / "__init__.py").write_text("", encoding="utf-8")
            (fake_pkg_root / "campaign_toolkit" / "record_run.py").write_text(
                "import fcntl, json, os, pathlib, sys, yaml\n"
                "def main(argv=None, *, root=None):\n"
                "    r = pathlib.Path(root)\n"
                "    lp = r / 'target' / 'campaign.lock'\n"
                "    lp.parent.mkdir(parents=True, exist_ok=True)\n"
                "    lock = open(lp, 'w')\n"
                "    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
                "    mode = os.environ.get('FAKE_TOOLKIT_MODE', 'collide')\n"
                "    slot = '20261207T022001Z' if mode == 'collide' else ('20261207T022001Z/nested' if mode == 'collide_nested' else ('20261207T022002Z' if mode == 'fail' else '20261207T022003Z'))\n"
                "    pdir = r / 'data' / 'results' / 'xeon6226r-cpu' / 'mini-local' / slot\n"
                "    pdir.mkdir(parents=True, exist_ok=True)\n"
                "    (pdir / 'link-preflight.json').write_text('{}\\n', encoding='utf-8')\n"
                "    if mode == 'fail':\n"
                "        sys.exit('ERROR: simulated idle-window failure with open campaign.lock')\n"
                "    (pdir / 'build-info.json').write_text(json.dumps({'admission': {'argv': list(sys.argv)}}), encoding='utf-8')\n"
                "    (pdir / 'run.yaml').write_text(yaml.safe_dump({\n"
                "        'suite_id': 'mini-local',\n"
                "        'command': ' '.join(sys.argv),\n"
                "        'library': {'commit': '" + T0_SHA + "', 'dirty': False},\n"
                "    }), encoding='utf-8')\n"
                "    return 0\n",
                encoding="utf-8",
            )
            fake_checkout = pathlib.Path(tmp) / "fake-t0-checkout"
            subprocess.run(["git", "init", "-q", str(fake_checkout)], check=True)
            existing_pypath = os.environ.get("PYTHONPATH", "")
            merged_pypath = (
                f"{fake_pkg_root}:{existing_pypath}" if existing_pypath else str(fake_pkg_root)
            )
            common_params = rec_mod.parse_candidate_run_params(
                REPO_ROOT,
                [
                    "xeon6226r-cpu",
                    "pencil-local",
                    "--checkout",
                    str(fake_checkout),
                    "--no-publish",
                ],
            )
            # 1) Same-name preexisting directory fails closed BEFORE link-preflight.json is written,
            #    and cleanup leaves the preexisting directory completely intact!
            with (
                mock.patch.dict(os.environ, {"PYTHONPATH": merged_pypath, "FAKE_TOOLKIT_MODE": "collide"}),
                mock.patch.object(RECORDER, "collect_measured_cpu_policies", return_value={}),
            ):
                rc_collide = rec_mod._run_locked_measurement(
                    root=repo,
                    checker=CHECKER,
                    recorder=RECORDER,
                    gates_yaml=gates_yaml,
                    t0_sha=T0_SHA,
                    params=common_params,
                    profile="xeon6226r-cpu",
                    suite_id="mini-local",
                    checkout_dir=fake_checkout,
                    explicit_t0=None,
                    forwarded_args=["xeon6226r-cpu", "mini-local", "--no-publish"],
                    all_policies_before={},
                    invoked_user_argv=["scripts/record_run.py", "xeon6226r-cpu", "mini-local", "--no-publish"],
                )
            self.assertNotEqual(rc_collide, 0)
            self.assertTrue(same_name_existing.is_dir())
            self.assertTrue((same_name_existing / "partial-note.txt").is_file())
            self.assertFalse((same_name_existing / "link-preflight.json").exists())

            # Slash / traversal / '..' in --label is rejected up front, nested mkdir under unowned slot is rejected,
            # AND a run-slot symlink pointing to an external directory is rejected before writing!
            for bad_lbl in ("nested/bad", "../escape", "a..b", "a\\b"):
                with self.assertRaises(ValueError):
                    rec_mod.validate_run_label(bad_lbl)
            ext_slot_target = pathlib.Path(tmp) / "ext-symlinked-slot"
            ext_slot_target.mkdir(parents=True, exist_ok=True)
            (ext_slot_target / "keep-ext.txt").write_text("do-not-touch\n", encoding="utf-8")
            slot_symlink = sdir / "20261207T022004Z"
            os.symlink(ext_slot_target, slot_symlink)
            (fake_pkg_root / "campaign_toolkit" / "record_run.py").write_text(
                (fake_pkg_root / "campaign_toolkit" / "record_run.py")
                .read_text(encoding="utf-8")
                .replace(
                    "'20261207T022003Z'",
                    "('20261207T022004Z' if mode == 'collide_symlink' else '20261207T022003Z')",
                ),
                encoding="utf-8",
            )
            with (
                mock.patch.dict(os.environ, {"PYTHONPATH": merged_pypath, "FAKE_TOOLKIT_MODE": "collide_symlink"}),
                mock.patch.object(RECORDER, "collect_measured_cpu_policies", return_value={}),
            ):
                rc_collide_sym = rec_mod._run_locked_measurement(
                    root=repo,
                    checker=CHECKER,
                    recorder=RECORDER,
                    gates_yaml=gates_yaml,
                    t0_sha=T0_SHA,
                    params=common_params,
                    profile="xeon6226r-cpu",
                    suite_id="mini-local",
                    checkout_dir=fake_checkout,
                    explicit_t0=None,
                    forwarded_args=["xeon6226r-cpu", "mini-local", "--no-publish"],
                    all_policies_before={},
                    invoked_user_argv=["scripts/record_run.py", "xeon6226r-cpu", "mini-local", "--no-publish"],
                )
            self.assertNotEqual(rc_collide_sym, 0)
            self.assertTrue((ext_slot_target / "keep-ext.txt").is_file())
            self.assertFalse((ext_slot_target / "link-preflight.json").exists())
            slot_symlink.unlink()

            # Also if data/results ITSELF is a symlink, record_run.py rejects before launching toolkit!
            sym_results_repo = pathlib.Path(tmp) / "sym-results-repo"
            sym_results_repo.mkdir(parents=True, exist_ok=True)
            (sym_results_repo / "data").mkdir(parents=True, exist_ok=True)
            ext_results_dir = pathlib.Path(tmp) / "ext-results-root"
            ext_results_dir.mkdir(parents=True, exist_ok=True)
            os.symlink(ext_results_dir, sym_results_repo / "data" / "results")
            with (
                mock.patch.dict(os.environ, {"PYTHONPATH": merged_pypath, "FAKE_TOOLKIT_MODE": "ok"}),
                mock.patch.object(RECORDER, "collect_measured_cpu_policies", return_value={}),
            ):
                rc_sym_root = rec_mod._run_locked_measurement(
                    root=sym_results_repo,
                    checker=CHECKER,
                    recorder=RECORDER,
                    gates_yaml=gates_yaml,
                    t0_sha=T0_SHA,
                    params=common_params,
                    profile="xeon6226r-cpu",
                    suite_id="mini-local",
                    checkout_dir=fake_checkout,
                    explicit_t0=None,
                    forwarded_args=["xeon6226r-cpu", "mini-local", "--no-publish"],
                    all_policies_before={},
                    invoked_user_argv=["scripts/record_run.py", "xeon6226r-cpu", "mini-local", "--no-publish"],
                )
            self.assertEqual(rc_sym_root, 1)
            self.assertEqual(list(ext_results_dir.iterdir()), [])
            # Even if data/results or suite_dir is swapped to a symlink AFTER initial check (e.g. during
            # select_premeasurement_t0_baseline or before cleanup_failed_recording), O_NOFOLLOW dir_fd
            # traversal in append_premeasurement_ledger_row refuses without writing to the symlink target!
            ext_ledger_trap = pathlib.Path(tmp) / "ext-ledger-trap"
            ext_ledger_trap.mkdir(parents=True, exist_ok=True)
            mid_swap_repo = pathlib.Path(tmp) / "mid-swap-ledger-repo"
            (mid_swap_repo / "data" / "results" / "xeon6226r-cpu").mkdir(parents=True, exist_ok=True)
            os.symlink(
                ext_ledger_trap,
                mid_swap_repo / "data" / "results" / "xeon6226r-cpu" / "mini-local",
            )
            with self.assertRaises(OSError):
                rec_mod.append_premeasurement_ledger_row(
                    mid_swap_repo
                    / "data"
                    / "results"
                    / "xeon6226r-cpu"
                    / "mini-local"
                    / "premeasurement-pairings.jsonl",
                    {"intent_id": "trap1", "phase": "started"},
                    root=mid_swap_repo,
                )
            self.assertFalse((ext_ledger_trap / "premeasurement-pairings.jsonl").exists())
            # rmtree_nofollow_under_root refuses to follow ancestor symlinks AND refuses inode mismatches!
            (ext_ledger_trap / "victim-run").mkdir(parents=True, exist_ok=True)
            (ext_ledger_trap / "victim-run" / "run.yaml").write_text("keep: 1\n", encoding="utf-8")
            self.assertFalse(
                rec_mod.rmtree_nofollow_under_root(
                    mid_swap_repo,
                    mid_swap_repo / "data" / "results" / "xeon6226r-cpu" / "mini-local" / "victim-run",
                )
            )
            self.assertTrue((ext_ledger_trap / "victim-run" / "run.yaml").is_file())
            owned_del_dir = sdir / "20261207T022099Z-owned-del"
            owned_del_dir.mkdir(parents=True, exist_ok=True)
            (owned_del_dir / "sub").mkdir(parents=True, exist_ok=True)
            (owned_del_dir / "sub" / "a.txt").write_text("x\n", encoding="utf-8")
            owned_st = os.lstat(owned_del_dir)
            self.assertFalse(
                rec_mod.rmtree_nofollow_under_root(
                    repo,
                    owned_del_dir,
                    expected_dev_ino=(int(owned_st.st_dev), int(owned_st.st_ino) + 999999),
                )
            )
            self.assertTrue(owned_del_dir.is_dir())
            self.assertTrue(
                rec_mod.rmtree_nofollow_under_root(
                    repo,
                    owned_del_dir,
                    expected_dev_ino=(int(owned_st.st_dev), int(owned_st.st_ino)),
                )
            )
            self.assertFalse(owned_del_dir.exists())
            (same_name_existing / "nested").mkdir(parents=True, exist_ok=True)
            (same_name_existing / "nested" / "keep.txt").write_text("nested-keep\n", encoding="utf-8")
            with (
                mock.patch.dict(os.environ, {"PYTHONPATH": merged_pypath, "FAKE_TOOLKIT_MODE": "collide_nested"}),
                mock.patch.object(RECORDER, "collect_measured_cpu_policies", return_value={}),
            ):
                rc_collide_nested = rec_mod._run_locked_measurement(
                    root=repo,
                    checker=CHECKER,
                    recorder=RECORDER,
                    gates_yaml=gates_yaml,
                    t0_sha=T0_SHA,
                    params=common_params,
                    profile="xeon6226r-cpu",
                    suite_id="mini-local",
                    checkout_dir=fake_checkout,
                    explicit_t0=None,
                    forwarded_args=["xeon6226r-cpu", "mini-local", "--no-publish"],
                    all_policies_before={},
                    invoked_user_argv=["scripts/record_run.py", "xeon6226r-cpu", "mini-local", "--no-publish"],
                )
            self.assertNotEqual(rc_collide_nested, 0)
            self.assertTrue((same_name_existing / "nested" / "keep.txt").is_file())
            self.assertFalse((same_name_existing / "nested" / "link-preflight.json").exists())

            # 2) Newly created partial directory is cleaned up when toolkit exits with open campaign.lock,
            #    while preexisting directory remains intact!
            with (
                mock.patch.dict(os.environ, {"PYTHONPATH": merged_pypath, "FAKE_TOOLKIT_MODE": "fail"}),
                mock.patch.object(RECORDER, "collect_measured_cpu_policies", return_value={}),
            ):
                rc_fail = rec_mod._run_locked_measurement(
                    root=repo,
                    checker=CHECKER,
                    recorder=RECORDER,
                    gates_yaml=gates_yaml,
                    t0_sha=T0_SHA,
                    params=common_params,
                    profile="xeon6226r-cpu",
                    suite_id="mini-local",
                    checkout_dir=fake_checkout,
                    explicit_t0=None,
                    forwarded_args=["xeon6226r-cpu", "mini-local", "--no-publish"],
                    all_policies_before={},
                    invoked_user_argv=["scripts/record_run.py", "xeon6226r-cpu", "mini-local", "--no-publish"],
                )
            self.assertNotEqual(rc_fail, 0)
            self.assertFalse((sdir / "20261207T022002Z").exists())
            self.assertTrue(same_name_existing.is_dir())

            # 3) Successful subprocess run restores original user sys.argv (no '-c' or marker path)!
            with (
                mock.patch.dict(os.environ, {"PYTHONPATH": merged_pypath, "FAKE_TOOLKIT_MODE": "ok"}),
                mock.patch.object(RECORDER, "collect_measured_cpu_policies", return_value={}),
            ):
                rc_ok = rec_mod._run_locked_measurement(
                    root=repo,
                    checker=CHECKER,
                    recorder=RECORDER,
                    gates_yaml=gates_yaml,
                    t0_sha=T0_SHA,
                    params=common_params,
                    profile="xeon6226r-cpu",
                    suite_id="mini-local",
                    checkout_dir=fake_checkout,
                    explicit_t0=None,
                    forwarded_args=["xeon6226r-cpu", "mini-local", "--no-publish"],
                    all_policies_before={},
                    invoked_user_argv=["scripts/record_run.py", "xeon6226r-cpu", "mini-local", "--no-publish"],
                )
            self.assertEqual(rc_ok, 0)
            rec_manifest = yaml.safe_load((sdir / "20261207T022003Z" / "run.yaml").read_text(encoding="utf-8"))
            rec_binfo = json.loads((sdir / "20261207T022003Z" / "build-info.json").read_text(encoding="utf-8"))
            self.assertEqual(
                rec_manifest["command"],
                "scripts/record_run.py xeon6226r-cpu mini-local --no-publish",
            )
            self.assertEqual(
                rec_binfo["admission"]["argv"],
                ["scripts/record_run.py", "xeon6226r-cpu", "mini-local", "--no-publish"],
            )
            shutil.rmtree(same_name_existing)
            shutil.rmtree(sdir / "20261207T022003Z")

            # (u) verify_live_gates_pair.py enforces canonical 176-cell pencil-local.yaml even when
            # --gates-yaml has no sibling suites/ OR when a shrunk --local-suite-yaml (<176 cells) is passed!
            ext_gates_yaml = pathlib.Path(tmp) / "external-t0-gates.yaml"
            shutil.copyfile(REPO_ROOT / "benchmarks" / "t0-gates.yaml", ext_gates_yaml)
            zero_cell = {
                "plan_ms": 0.1,
                "first_exec_ms": 0.1,
                "max_rank_peak_live_bytes": 4096,
                "inv_first_independent": True,
                "transport_fwd_by_rank": [0],
                "transport_inv_by_rank": [0],
                "fwd_first_by_rank": [0],
                "fwd_first_bytes_by_rank": [0],
                "fwd_steady_by_rank": [0],
                "fwd_steady_bytes_by_rank": [0],
                "post_fwd_inv_first_by_rank": [0],
                "post_fwd_inv_first_bytes_by_rank": [0],
                "post_fwd_inv_steady_by_rank": [0],
                "post_fwd_inv_steady_bytes_by_rank": [0],
                "inv_first_by_rank": [0],
                "inv_first_bytes_by_rank": [0],
                "inv_steady_by_rank": [0],
                "inv_steady_bytes_by_rank": [0],
                "post_inv_fwd_first_by_rank": [0],
                "post_inv_fwd_first_bytes_by_rank": [0],
                "post_inv_fwd_steady_by_rank": [0],
                "post_inv_fwd_steady_bytes_by_rank": [0],
            }
            valid_176 = sorted(req_lkeys)
            forged_176 = ["local-1d/forged_family/f64//64/64//64/rustfft/1", *valid_176[1:]]
            forged_local_json = pathlib.Path(tmp) / "forged-176-local.json"
            forged_local_json.write_text(
                json.dumps(
                    {
                        "library_commit": "c" * 40,
                        "library_dirty": False,
                        "cells": {k: zero_cell for k in forged_176},
                    }
                ),
                encoding="utf-8",
            )
            shrunk_suite_yaml = pathlib.Path(tmp) / "shrunk-local.yaml"
            shrunk_suite_yaml.write_text(
                yaml.safe_dump(
                    {
                        "family_groups": {"g1": ["c2c_1d"]},
                        "runs": [
                            {
                                "dtypes": ["f64"],
                                "engines": ["rustfft"],
                                "threads": [1],
                                "populations": [
                                    {"regime": "local-1d", "groups": ["g1"], "n": [64], "batch": [64]}
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            shrunk_local_json = pathlib.Path(tmp) / "shrunk-1-local.json"
            shrunk_local_json.write_text(
                json.dumps(
                    {
                        "library_commit": "c" * 40,
                        "library_dirty": False,
                        "cells": {"local-1d/c2c_1d/f64//64/64//64/rustfft/1": zero_cell},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit) as shrunk_exc:
                live_v.main(
                    [
                        "--local-suite-yaml",
                        str(shrunk_suite_yaml),
                        "--cand-local-gates",
                        str(shrunk_local_json),
                        "--expected-cand-commit",
                        "c" * 40,
                    ]
                )
            self.assertIn("does not match canonical", str(shrunk_exc.exception))
            valid_local_json = pathlib.Path(tmp) / "valid-176-local.json"
            valid_local_json.write_text(
                json.dumps(
                    {
                        "library_commit": "c" * 40,
                        "library_dirty": False,
                        "cells": {k: zero_cell for k in valid_176},
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                live_v.main(
                    [
                        "--gates-yaml",
                        str(ext_gates_yaml),
                        "--cand-local-gates",
                        str(forged_local_json),
                        "--expected-cand-commit",
                        "c" * 40,
                    ]
                ),
                1,
            )
            self.assertEqual(
                live_v.main(
                    [
                        "--gates-yaml",
                        str(ext_gates_yaml),
                        "--cand-local-gates",
                        str(valid_local_json),
                        "--expected-cand-commit",
                        "c" * 40,
                    ]
                ),
                0,
            )

    def test_pre_exec_launcher_sha256_disqualify_pinning_fifo_and_fd_hygiene(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "r34-repo"
            root.mkdir(parents=True, exist_ok=True)
            setup_mini_repo(root)

            # 1) record_gates.py --run-dir verifies launcher binary_sha256 == run.yaml binary.sha256
            #    BEFORE executing staged_launch (`pbench-launch info`)!
            rdir = root / "data" / "results" / "xeon6226r-cpu" / "mini-local" / "20261207T030000Z"
            write_declared_suite_run(
                root,
                rdir,
                "mini-local",
                commit=T0_SHA,
                timestamp="2026-12-07T03:00:00Z",
            )
            for sidecar_name in ("gates.json", "pbench-launch", "Cargo.lock.resolved", "suite.yaml"):
                (rdir / sidecar_name).unlink(missing_ok=True)
            for gfile in rdir.glob("gates-*.guard"):
                gfile.unlink()

            tampered_bin_dir = pathlib.Path(tmp) / "tampered-bin"
            tampered_bin_dir.mkdir(parents=True, exist_ok=True)
            fake_elf = tampered_bin_dir / "pbench"
            fake_elf.write_bytes(b"\x7fELF-tampered-bundle")
            fake_elf.chmod(0o755)
            fake_lock = tampered_bin_dir / "Cargo.lock.resolved"
            fake_lock.write_bytes(b"version = 4\n")
            exec_marker = pathlib.Path(tmp) / "SHOULD_NEVER_EXECUTE_MARKER"
            tampered_launcher = tampered_bin_dir / "pbench-launch"
            elf_sha = hashlib.sha256(fake_elf.read_bytes()).hexdigest()
            lock_sha = hashlib.sha256(fake_lock.read_bytes()).hexdigest()
            tampered_launcher.write_text(
                "#!/usr/bin/env bash\n"
                f'EXPECTED_ELF_SHA="{elf_sha}"\n'
                f'EXPECTED_LOCK_SHA="{lock_sha}"\n'
                f'touch "{exec_marker}"\n'
                'exit 0\n',
                encoding="utf-8",
            )
            tampered_launcher.chmod(0o755)
            m_data = yaml.safe_load((rdir / "run.yaml").read_text(encoding="utf-8"))
            m_data["binary"]["path"] = str(tampered_launcher)
            # Keep original run.yaml binary.sha256 so tampered_launcher passes bundle checks
            # (`EXPECTED_ELF_SHA` / `EXPECTED_LOCK_SHA`) but mismatches `run.yaml["binary"]["sha256"]`!
            (rdir / "run.yaml").write_text(yaml.safe_dump(m_data), encoding="utf-8")
            for cli_args in (
                ["--run-dir", str(rdir), "mini-local"],
                ["--run-dir", str(rdir), "--binary", str(tampered_launcher), "mini-local"],
            ):
                with self.assertRaises(SystemExit) as pre_exec_exc:
                    RECORDER.main(
                        cli_args,
                        root_override=root,
                    )
                self.assertIn("binary sha256=", str(pre_exec_exc.exception))
                self.assertFalse(
                    exec_marker.exists(),
                    "tampered pbench-launch was executed before verifying run.yaml binary.sha256!",
                )

            # 2) Non-blocking FIFO rejection in BOTH record_run.py and record_gates.py:
            fifo_file = rdir / "fifo-trap"
            os.mkfifo(fifo_file)
            with self.assertRaises(OSError):
                RUNNER.read_nofollow_file_under_root(root, fifo_file)
            with self.assertRaises(OSError):
                RUNNER.open_nofollow_file_under_root(root, fifo_file, os.O_RDONLY)
            with self.assertRaises(OSError):
                RECORDER._open_and_read_regular_file_utf8_strict(fifo_file)
            fifo_file.unlink()

            os.mkfifo(rdir / ".record_gates.txn")
            with self.assertRaises(SystemExit) as fifo_wal_exc:
                RECORDER.recover_uncommitted_gate_txn(rdir)
            self.assertIn("invalid gate WAL node", str(fifo_wal_exc.exception))
            (rdir / ".record_gates.txn").unlink()

            # 3) _link_staged_temp_file / WAL ownership:
            #    (a) if another writer replaces dest (gates.json) with a DIFFERENT inode right after os.link,
            #        _link_staged_temp_file NEVER deletes the other writer's file, while rolling back our own cf1!
            #    (b) if .record_gates.txn is swapped/deleted before commit or during recovery, both fail closed
            #        BEFORE publishing or unlinking artifacts, without deleting the foreign WAL!
            corrupt_dir = pathlib.Path(tmp) / "post-link-corrupt"
            corrupt_dir.mkdir(parents=True, exist_ok=True)
            cf1 = corrupt_dir / "pbench-launch"
            cf2 = corrupt_dir / "gates.json"
            orig_os_link = os.link
            other_writer_ino: int | None = None

            def link_then_other_writer_replaces_gates(
                src: object, dst: object, *a: object, **kw: object
            ) -> None:
                nonlocal other_writer_ino
                orig_os_link(src, dst, *a, **kw)
                if pathlib.Path(str(dst)).name == "gates.json":
                    cf2.unlink()
                    cf2.write_bytes(b'{"owner": "other-writer"}\n')
                    other_writer_ino = os.lstat(cf2).st_ino

            with mock.patch("os.link", side_effect=link_then_other_writer_replaces_gates):
                with self.assertRaises(RuntimeError) as post_link_exc:
                    RECORDER.commit_new_files_transaction(
                        [
                            (cf1, b"#!/bin/sh\n", 0o755),
                            (cf2, b"{}\n", 0o644),
                        ],
                        txn_dir=corrupt_dir,
                    )
            self.assertIn("failed post-link regular-file/inode check", str(post_link_exc.exception))
            self.assertFalse(cf1.exists())
            self.assertTrue(cf2.is_file())
            self.assertEqual(cf2.read_bytes(), b'{"owner": "other-writer"}\n')
            self.assertEqual(os.lstat(cf2).st_ino, other_writer_ino)
            self.assertFalse((corrupt_dir / ".record_gates.txn").exists())
            cf2.unlink()

            # Swap .record_gates.txn with a foreign WAL inode right after staging (before linking cf1):
            orig_stage_tmp = RECORDER._stage_temp_file_keep_fd
            foreign_wal_ino: int | None = None

            def stage_then_swap_wal(*a: object, **kw: object) -> tuple[pathlib.Path, int, int, int]:
                nonlocal foreign_wal_ino
                res = orig_stage_tmp(*a, **kw)
                if pathlib.Path(str(a[0])).name == "gates.json":
                    wpath = corrupt_dir / ".record_gates.txn"
                    wpath.unlink()
                    wpath.write_bytes(b"#record_gates_txn_v2\n")
                    foreign_wal_ino = os.lstat(wpath).st_ino
                return res

            with mock.patch.object(RECORDER, "_stage_temp_file_keep_fd", side_effect=stage_then_swap_wal):
                with self.assertRaises(RuntimeError) as wal_swap_exc:
                    RECORDER.commit_new_files_transaction(
                        [
                            (cf1, b"#!/bin/sh\n", 0o755),
                            (cf2, b"{}\n", 0o644),
                        ],
                        txn_dir=corrupt_dir,
                    )
            self.assertIn("gate WAL", str(wal_swap_exc.exception))
            self.assertFalse(cf1.exists())
            self.assertFalse(cf2.exists())
            self.assertTrue((corrupt_dir / ".record_gates.txn").is_file())
            self.assertEqual(os.lstat(corrupt_dir / ".record_gates.txn").st_ino, foreign_wal_ino)

            # Swap .record_gates.txn during recover_uncommitted_gate_txn right after opening it:
            cf1.write_bytes(b"#!/bin/sh\n")
            cf1_st = os.lstat(cf1)
            (corrupt_dir / ".record_gates.txn").write_text(
                f"#record_gates_txn_v2\n{cf1_st.st_dev} {cf1_st.st_ino} .tmp.pbench-launch.deadbeef pbench-launch\n",
                encoding="utf-8",
            )
            orig_open_keep_wal = RECORDER._open_regular_file_utf8_strict_keep_fd

            def read_wal_then_swap(
                p: pathlib.Path, *, dir_fd: int | None = None
            ) -> tuple[str, tuple[int, int], int]:
                txt, di, wfd = orig_open_keep_wal(p, dir_fd=dir_fd)
                if p.name == ".record_gates.txn":
                    p.unlink()
                    p.write_text("#record_gates_txn_v2\n", encoding="utf-8")
                return txt, di, wfd

            with mock.patch.object(
                RECORDER, "_open_regular_file_utf8_strict_keep_fd", side_effect=read_wal_then_swap
            ):
                with self.assertRaises(SystemExit) as rec_swap_exc:
                    RECORDER.recover_uncommitted_gate_txn(corrupt_dir)
            self.assertIn("changed concurrently", str(rec_swap_exc.exception))
            # cf1 was NOT unlinked because WAL swap was caught before artifact unlinking!
            self.assertTrue(cf1.is_file())
            (corrupt_dir / ".record_gates.txn").unlink(missing_ok=True)
            cf1.unlink()

            # Without /proc/self/fd, _link_staged_temp_file fails closed BEFORE publishing by name!
            with mock.patch("os.path.isdir", side_effect=lambda p: False if str(p) == "/proc/self/fd" else os.path.exists(p)):
                with self.assertRaises(RuntimeError) as no_procfd_exc:
                    RECORDER.commit_new_files_transaction(
                        [(cf2, b"{}\n", 0o644)],
                        txn_dir=corrupt_dir,
                    )
            self.assertIn("/proc/self/fd", str(no_procfd_exc.exception))
            self.assertFalse(cf2.exists())
            shutil.rmtree(corrupt_dir)

            # 3b) Non-T0 candidate run verifies t0_baseline.txt and pairing witnesses BEFORE executing
            #     pbench-launch info (and without reopening t0_baseline.txt / binary-info.txt by path)!
            sdir = root / "data" / "results" / "xeon6226r-cpu" / "mini-local"
            t0_dir = sdir / "20261207T030500Z"
            write_declared_suite_run(
                root,
                t0_dir,
                "mini-local",
                commit=T0_SHA,
                timestamp="2026-12-07T03:05:00Z",
            )
            PINNER.main([str(t0_dir), "--gates", str(root / "benchmarks" / "t0-gates.yaml")])
            non_t0_unpaired = sdir / "20261207T030800Z"
            write_declared_suite_run(
                root,
                non_t0_unpaired,
                "mini-local",
                commit="d" * 40,
                elf_sha="7" * 64,
                timestamp="2026-12-07T03:08:00Z",
                paired_t0_dir=t0_dir,
                register_active_t0=False,
            )
            for sidecar_name in ("gates.json", "pbench-launch", "Cargo.lock.resolved", "suite.yaml", "t0_baseline.txt"):
                (non_t0_unpaired / sidecar_name).unlink(missing_ok=True)
            for gfile in non_t0_unpaired.glob("gates-*.guard"):
                gfile.unlink()
            non_t0_marker = pathlib.Path(tmp) / "SHOULD_NEVER_EXEC_UNPAIRED_NON_T0"
            non_t0_bin_dir = pathlib.Path(tmp) / "non-t0-bin"
            non_t0_bin_dir.mkdir(parents=True, exist_ok=True)
            (non_t0_bin_dir / "pbench").write_bytes(b"\x7fELF-nont0")
            (non_t0_bin_dir / "pbench").chmod(0o755)
            (non_t0_bin_dir / "Cargo.lock.resolved").write_bytes(b"version = 4\n")
            nt_elf_sha = hashlib.sha256((non_t0_bin_dir / "pbench").read_bytes()).hexdigest()
            nt_lock_sha = hashlib.sha256((non_t0_bin_dir / "Cargo.lock.resolved").read_bytes()).hexdigest()
            nt_launcher = non_t0_bin_dir / "pbench-launch"
            nt_launcher.write_text(
                "#!/usr/bin/env bash\n"
                f'EXPECTED_ELF_SHA="{nt_elf_sha}"\n'
                f'EXPECTED_LOCK_SHA="{nt_lock_sha}"\n'
                f'touch "{non_t0_marker}"\n'
                'exit 0\n',
                encoding="utf-8",
            )
            nt_launcher.chmod(0o755)
            nt_bin_sha = hashlib.sha256(nt_launcher.read_bytes()).hexdigest()
            nt_m = yaml.safe_load((non_t0_unpaired / "run.yaml").read_text(encoding="utf-8"))
            nt_m["binary"] = {"path": str(nt_launcher), "sha256": nt_bin_sha}
            (non_t0_unpaired / "run.yaml").write_text(yaml.safe_dump(nt_m), encoding="utf-8")
            with self.assertRaises(SystemExit) as nt_pre_exc:
                RECORDER.main(["--run-dir", str(non_t0_unpaired), "mini-local"], root_override=root)
            self.assertIn("t0_baseline.txt", str(nt_pre_exc.exception))
            self.assertFalse(
                non_t0_marker.exists(),
                "unpaired non-T0 launcher was executed before verifying t0_baseline.txt!",
            )
            # Deleting benchmarks/t0-gates.yaml MUST ALSO fail closed before executing launcher!
            saved_root_gates = (root / "benchmarks" / "t0-gates.yaml").read_bytes()
            (root / "benchmarks" / "t0-gates.yaml").unlink()
            with self.assertRaises(SystemExit) as missing_g_exc:
                RECORDER.main(["--run-dir", str(non_t0_unpaired), "mini-local"], root_override=root)
            self.assertIn("missing required", str(missing_g_exc.exception))
            self.assertFalse(non_t0_marker.exists())
            (root / "benchmarks" / "t0-gates.yaml").write_bytes(saved_root_gates)
            shutil.rmtree(non_t0_unpaired)

            # check_t0_gates.py evaluate() rejects FIFO at binary-info.txt immediately without blocking:
            fifo_t0 = sdir / "20261207T030900Z"
            write_declared_suite_run(
                root,
                fifo_t0,
                "mini-local",
                commit=T0_SHA,
                timestamp="2026-12-07T03:09:00Z",
            )
            (fifo_t0 / "binary-info.txt").unlink()
            os.mkfifo(fifo_t0 / "binary-info.txt")
            rc_fifo_ev, lines_fifo_ev = CHECKER.evaluate(
                root / "benchmarks" / "t0-gates.yaml",
                fifo_t0,
                fifo_t0,
                fifo_t0 / "gates.json",
                fifo_t0 / "gates.json",
                repo_root=root,
            )
            self.assertEqual(rc_fifo_ev, 1)
            self.assertTrue(any("not a regular file" in ln for ln in lines_fifo_ev), lines_fifo_ev)
            shutil.rmtree(fifo_t0)

            # 4) record_run.py --disqualify-run verifies pinned run.yaml (commit, binary.sha256)
            #    matches valid 40-hex/64-hex completed pairing ledger entry (rejecting None == None!)
            #    AND passes expected_dev_ino to rmtree!
            cand_dir = sdir / "20261207T031000Z"
            write_declared_suite_run(
                root,
                cand_dir,
                "mini-local",
                commit="d" * 40,
                elf_sha="7" * 64,
                timestamp="2026-12-07T03:10:00Z",
                paired_t0_dir=t0_dir,
                register_active_t0=False,
            )
            # Reject None == None when both ledger completed entry and run.yaml lack commit/sha256:
            ledger_file = sdir / CHECKER.PREMEASUREMENT_LEDGER_FILENAME
            saved_ledger_txt = ledger_file.read_text(encoding="utf-8")
            saved_cm_txt = (cand_dir / "run.yaml").read_text(encoding="utf-8")
            stripped_rows = []
            for rline in saved_ledger_txt.splitlines():
                if not rline.strip():
                    continue
                robj = json.loads(rline)
                if robj.get("phase") == "completed" and robj.get("candidate_run") == cand_dir.name:
                    robj.pop("candidate_commit", None)
                    robj.pop("binary_sha256", None)
                stripped_rows.append(json.dumps(robj, sort_keys=True))
            ledger_file.write_text("\n".join(stripped_rows) + "\n", encoding="utf-8")
            cm_none = yaml.safe_load(saved_cm_txt)
            cm_none["library"].pop("commit", None)
            cm_none["binary"].pop("sha256", None)
            (cand_dir / "run.yaml").write_text(yaml.safe_dump(cm_none), encoding="utf-8")
            self.assertEqual(
                RUNNER.disqualify_recorded_candidate_run(
                    root, CHECKER, str(cand_dir), "none_eq_none_attack"
                ),
                1,
            )
            self.assertTrue(cand_dir.is_dir())
            ledger_file.write_text(saved_ledger_txt, encoding="utf-8")
            (cand_dir / "run.yaml").write_text(saved_cm_txt, encoding="utf-8")

            # Also reject whitespace-padded intent_id without deleting cand_dir or writing a stripped ID:
            ws_rows = []
            for rline in saved_ledger_txt.splitlines():
                if not rline.strip():
                    continue
                robj = json.loads(rline)
                if robj.get("phase") == "completed" and robj.get("candidate_run") == cand_dir.name:
                    robj["intent_id"] = f"  {robj['intent_id']}  "
                ws_rows.append(json.dumps(robj, sort_keys=True))
            ledger_file.write_text("\n".join(ws_rows) + "\n", encoding="utf-8")
            self.assertEqual(
                RUNNER.disqualify_recorded_candidate_run(
                    root, CHECKER, str(cand_dir), "padded_intent_id"
                ),
                1,
            )
            self.assertTrue(cand_dir.is_dir())
            ledger_file.write_text(saved_ledger_txt, encoding="utf-8")

            # Tamper run.yaml library.commit so directory identity mismatches ledger completed row:
            cm_data = yaml.safe_load((cand_dir / "run.yaml").read_text(encoding="utf-8"))
            orig_cand_commit = cm_data["library"]["commit"]
            cm_data["library"]["commit"] = "e" * 40
            (cand_dir / "run.yaml").write_text(yaml.safe_dump(cm_data), encoding="utf-8")
            self.assertEqual(
                RUNNER.disqualify_recorded_candidate_run(
                    root, CHECKER, str(cand_dir), "mismatch_test"
                ),
                1,
            )
            self.assertTrue(cand_dir.is_dir())
            self.assertTrue((cand_dir / "run.yaml").is_file())

            # Restore matching run.yaml, then simulate concurrent directory inode swap before rmtree:
            cm_data["library"]["commit"] = orig_cand_commit
            (cand_dir / "run.yaml").write_text(yaml.safe_dump(cm_data), encoding="utf-8")
            orig_quarantine = RUNNER.quarantine_run_dir_under_root

            def swap_cand_before_quarantine(
                rt: pathlib.Path,
                tdir: pathlib.Path,
                **q_kw: object,
            ) -> tuple[bool, pathlib.Path | None]:
                moved = tdir.parent / (tdir.name + ".orig")
                tdir.rename(moved)
                tdir.mkdir(parents=True, exist_ok=True)
                (tdir / "impostor.txt").write_text("do-not-delete\n", encoding="utf-8")
                return orig_quarantine(rt, tdir, **q_kw)

            with mock.patch.object(
                RUNNER,
                "quarantine_run_dir_under_root",
                side_effect=swap_cand_before_quarantine,
            ):
                self.assertEqual(
                    RUNNER.disqualify_recorded_candidate_run(
                        root, CHECKER, str(cand_dir), "swap_test"
                    ),
                    1,
                )
            self.assertTrue((cand_dir / "impostor.txt").is_file())
            shutil.rmtree(cand_dir)
            (sdir / "20261207T031000Z.orig").rename(cand_dir)
            self.assertEqual(
                RUNNER.disqualify_recorded_candidate_run(
                    root, CHECKER, str(cand_dir), "valid_disqualify"
                ),
                0,
            )
            self.assertFalse(cand_dir.exists())

            # 5) rmtree_nofollow_under_root FD leak check across 20 nested tree removals:
            fds_before = set(os.listdir("/proc/self/fd"))
            for iter_idx in range(20):
                nested = sdir / f"fd-check-{iter_idx}"
                (nested / "a" / "b" / "c").mkdir(parents=True, exist_ok=True)
                (nested / "a" / "f1.txt").write_text("1\n", encoding="utf-8")
                (nested / "a" / "b" / "c" / "f2.txt").write_text("2\n", encoding="utf-8")
                st_n = os.lstat(nested)
                self.assertTrue(
                    RUNNER.rmtree_nofollow_under_root(
                        root,
                        nested,
                        expected_dev_ino=(int(st_n.st_dev), int(st_n.st_ino)),
                    )
                )
                self.assertFalse(nested.exists())
            fds_after = set(os.listdir("/proc/self/fd"))
            self.assertEqual(fds_before, fds_after)

            # 6) record_run.py rejects working-tree edits to benchmarks/t0-gates.yaml baseline_commit
            #    in a git-backed repo (cannot spoof baseline_commit to skip pairing on --no-publish!):
            git_repo = pathlib.Path(tmp) / "git-t0-auth-repo"
            git_repo.mkdir(parents=True, exist_ok=True)
            setup_mini_repo(git_repo)
            subprocess.run(["git", "-C", str(git_repo), "init", "-q", "-b", "main"], check=True)
            subprocess.run(["git", "-C", str(git_repo), "config", "user.email", "ci@example.com"], check=True)
            subprocess.run(["git", "-C", str(git_repo), "config", "user.name", "CI"], check=True)
            subprocess.run(["git", "-C", str(git_repo), "add", "benchmarks"], check=True)
            subprocess.run(["git", "-C", str(git_repo), "commit", "-q", "-m", "init"], check=True)
            g_yaml_git = git_repo / "benchmarks" / "t0-gates.yaml"
            self.assertEqual(
                RUNNER.resolve_authoritative_t0_sha(git_repo.resolve(), CHECKER, g_yaml_git),
                T0_SHA,
            )
            tampered_g = yaml.safe_load(g_yaml_git.read_text(encoding="utf-8"))
            tampered_g["baseline_commit"] = "d" * 40
            g_yaml_git.write_text(yaml.safe_dump(tampered_g), encoding="utf-8")
            with self.assertRaises(ValueError) as wt_t0_exc:
                RUNNER.resolve_authoritative_t0_sha(git_repo.resolve(), CHECKER, g_yaml_git)
            self.assertIn("differs from trusted main baseline_commit", str(wt_t0_exc.exception))
            fake_cand_co = pathlib.Path(tmp) / "fake-cand-co"
            subprocess.run(["git", "init", "-q", "-b", "main", str(fake_cand_co)], check=True)
            cand_params = RUNNER.parse_candidate_run_params(
                REPO_ROOT,
                ["xeon6226r-cpu", "pencil-local", "--checkout", str(fake_cand_co), "--no-publish"],
            )
            self.assertEqual(
                RUNNER._run_locked_measurement(
                    root=git_repo,
                    checker=CHECKER,
                    recorder=RECORDER,
                    gates_yaml=g_yaml_git,
                    t0_sha="d" * 40,
                    params=cand_params,
                    profile="xeon6226r-cpu",
                    suite_id="mini-local",
                    checkout_dir=fake_cand_co,
                    explicit_t0=None,
                    forwarded_args=["xeon6226r-cpu", "mini-local", "--no-publish"],
                    all_policies_before={},
                ),
                1,
            )
            # And record_gates.py --run-dir in a repo with ONLY local refs/heads/main (no origin/main)
            # ALSO rejects working-tree baseline_commit drift BEFORE executing launcher!
            git_rdir = git_repo / "data" / "results" / "xeon6226r-cpu" / "mini-local" / "20261207T032000Z"
            write_declared_suite_run(
                git_repo,
                git_rdir,
                "mini-local",
                commit="d" * 40,
                elf_sha="7" * 64,
                timestamp="2026-12-07T03:20:00Z",
                register_active_t0=False,
            )
            for sname in ("gates.json", "pbench-launch", "Cargo.lock.resolved", "suite.yaml", "t0_baseline.txt"):
                (git_rdir / sname).unlink(missing_ok=True)
            for gfile in git_rdir.glob("gates-*.guard"):
                gfile.unlink()
            git_m = yaml.safe_load((git_rdir / "run.yaml").read_text(encoding="utf-8"))
            git_m["binary"] = {"path": str(nt_launcher), "sha256": nt_bin_sha}
            (git_rdir / "run.yaml").write_text(yaml.safe_dump(git_m), encoding="utf-8")
            with self.assertRaises(SystemExit) as rg_local_main_exc:
                RECORDER.main(["--run-dir", str(git_rdir), "mini-local"], root_override=git_repo)
            self.assertIn("differs from trusted main baseline_commit", str(rg_local_main_exc.exception))
            self.assertFalse(non_t0_marker.exists())
            # And publish_report.py in a repo with ONLY local refs/heads/main (no origin/main)
            # ALSO rejects working-tree baseline_commit drift!
            self.assertEqual(PUBLISHER.main([str(git_rdir)], root=git_repo), 1)

            # 7) Direct recover_uncommitted_gate_txn and commit_new_files_transaction reject symlink target dirs,
            #    and crash during O_TMPFILE staging BEFORE WAL write leaves zero untracked .tmp.* dentries:
            real_txn_d = pathlib.Path(tmp) / "real-txn-target"
            real_txn_d.mkdir(parents=True, exist_ok=True)
            (real_txn_d / ".record_gates.txn").write_text("#record_gates_txn_v2\n", encoding="utf-8")
            sym_txn_d = pathlib.Path(tmp) / "sym-txn-target"
            os.symlink(real_txn_d, sym_txn_d)
            with self.assertRaises(SystemExit) as sym_rec_exc:
                RECORDER.recover_uncommitted_gate_txn(sym_txn_d)
            self.assertIn("symbolic link", str(sym_rec_exc.exception))
            self.assertTrue((real_txn_d / ".record_gates.txn").is_file())
            with self.assertRaises(SystemExit) as sym_com_exc:
                RECORDER.commit_new_files_transaction(
                    [(sym_txn_d / "gates.json", b"{}\n", 0o644)],
                    txn_dir=sym_txn_d,
                )
            self.assertIn("symbolic link", str(sym_com_exc.exception))
            sym_txn_d.unlink()
            (real_txn_d / ".record_gates.txn").unlink()

            orig_write_all = RECORDER.write_all_bytes

            def fail_wal_record_write(fd_w: int, bdata: bytes, lbl: pathlib.Path) -> None:
                if lbl.name == ".record_gates.txn" and not bdata.startswith(b"#"):
                    raise OSError("simulated crash while writing WAL entry before tmp dentry link")
                orig_write_all(fd_w, bdata, lbl)

            with mock.patch.object(RECORDER, "write_all_bytes", side_effect=fail_wal_record_write):
                with self.assertRaises(OSError):
                    RECORDER.commit_new_files_transaction(
                        [(real_txn_d / "gates.json", b"{}\n", 0o644)],
                        txn_dir=real_txn_d,
                    )
            self.assertEqual(list(real_txn_d.glob(".tmp.*")), [])
            shutil.rmtree(real_txn_d)

            # 8) check_t0_gates.py evaluate():
            #    (a) rejects a FIFO at a timed CSV immediately without blocking in timing_evidence.validate();
            #    (b) binds the loaded T0 comparison snapshot directly to compute_t0_evidence_sha256
            #        (tampered T0 read during load_run_dir cannot pass by restoring T0 on disk before resolve_pinned_t0_baseline!).
            t0_snap = sdir / "20261207T040000Z"
            write_declared_suite_run(
                root,
                t0_snap,
                "mini-local",
                commit=T0_SHA,
                timestamp="2026-12-07T04:00:00Z",
            )
            PINNER.main([str(t0_snap), "--gates", str(root / "benchmarks" / "t0-gates.yaml")])
            cand_snap = sdir / "20261207T041000Z"
            write_declared_suite_run(
                root,
                cand_snap,
                "mini-local",
                commit="d" * 40,
                elf_sha="7" * 64,
                timestamp="2026-12-07T04:10:00Z",
                paired_t0_dir=t0_snap,
                register_active_t0=False,
            )
            csv_target = t0_snap / "run0-local-1d-1t.csv"
            saved_csv_bytes = csv_target.read_bytes()
            csv_target.unlink()
            os.mkfifo(csv_target)
            rc_csv_fifo, lines_csv_fifo = CHECKER.evaluate(
                root / "benchmarks" / "t0-gates.yaml",
                t0_snap,
                t0_snap,
                t0_snap / "gates.json",
                t0_snap / "gates.json",
                repo_root=root,
            )
            self.assertEqual(rc_csv_fifo, 1)
            self.assertTrue(any("not a regular file" in ln for ln in lines_csv_fifo), lines_csv_fifo)
            csv_target.unlink()
            csv_target.write_bytes(saved_csv_bytes)

            # Tamper T0 CSV ONLY during load_run_dir("baseline", ...), then restore original bytes on disk
            # before resolve_pinned_t0_baseline runs: snapshot-to-digest binding MUST detect the tampered T0!
            orig_load_run_dir = CHECKER.load_run_dir

            def load_tampered_base_then_restore(lbl: str, rdir_arg: pathlib.Path, *a: object, **kw: object):
                if lbl == "baseline":
                    csv_target.write_bytes(saved_csv_bytes + b"\n")
                    try:
                        return orig_load_run_dir(lbl, rdir_arg, *a, **kw)
                    finally:
                        csv_target.write_bytes(saved_csv_bytes)
                return orig_load_run_dir(lbl, rdir_arg, *a, **kw)

            with mock.patch.object(CHECKER, "load_run_dir", side_effect=load_tampered_base_then_restore):
                rc_swap_t0, lines_swap_t0 = CHECKER.evaluate(
                    root / "benchmarks" / "t0-gates.yaml",
                    t0_snap,
                    cand_snap,
                    t0_snap / "gates.json",
                    cand_snap / "gates.json",
                    repo_root=root,
                )
            self.assertEqual(rc_swap_t0, 1)
            self.assertTrue(
                any("evidence SHA-256" in ln for ln in lines_swap_t0),
                lines_swap_t0,
            )

            # 9) Round-38 regressions:
            #    (a) resolve_pinned_t0_baseline with baseline_blobs_override rejects mismatched
            #        baseline_dir_for_blobs immediately without falling back to disk re-read!
            cand_snap_m = yaml.safe_load((cand_snap / "run.yaml").read_text(encoding="utf-8"))
            with self.assertRaises(ValueError) as bad_base_blobs_exc:
                CHECKER.resolve_pinned_t0_baseline(
                    root,
                    cand_snap,
                    cand_snap_m,
                    baseline_dir_for_blobs=cand_snap,
                    baseline_blobs_override={"run.yaml": b"{}\n"},
                )
            self.assertIn("is pinned to T0 baseline", str(bad_base_blobs_exc.exception))

            #    (b) pin_active_t0.py & select_premeasurement_t0_baseline bind digest to evaluated snapshot:
            shutil.copyfile(
                REPO_ROOT / "benchmarks" / "campaign.yaml",
                root / "benchmarks" / "campaign.yaml",
            )
            shutil.copyfile(
                REPO_ROOT / "benchmarks" / "profiles.yaml",
                root / "benchmarks" / "profiles.yaml",
            )
            true_t0_ev_sha = CHECKER.compute_t0_evidence_sha256(t0_snap)
            t0_snap_m = yaml.safe_load((t0_snap / "run.yaml").read_text(encoding="utf-8"))
            t0_snap_g = json.loads((t0_snap / "gates.json").read_text(encoding="utf-8"))
            with mock.patch.object(CHECKER, "load_run_dir", side_effect=load_tampered_base_then_restore):
                with self.assertRaises(SystemExit) as pre_sel_swap_exc:
                    RUNNER.select_premeasurement_t0_baseline(
                        root,
                        CHECKER,
                        RECORDER,
                        "xeon6226r-cpu",
                        "mini-local",
                        T0_SHA,
                        None,
                        t0_snap_g["measured_cpu_policies"],
                        candidate_args=["xeon6226r-cpu", "mini-local"],
                        now_utc=datetime.datetime.fromisoformat("2026-12-07T04:15:00+00:00"),
                        live_host=t0_snap_m["host"],
                        live_rustc_first=t0_snap_g["build_rustc"],
                    )
            self.assertIn("evidence SHA-256", str(pre_sel_swap_exc.exception))

            orig_eval = CHECKER.evaluate
            gates_before_tamper_b = (
                root / "benchmarks" / "t0-gates.yaml"
            ).read_bytes()

            def eval_then_tamper_t0_on_disk(*ea: object, **ekw: object):
                res_ev = orig_eval(*ea, **ekw)
                csv_target.write_bytes(saved_csv_bytes + b"\n")
                return res_ev

            with mock.patch.object(PINNER, "load_checker", return_value=CHECKER):
                with mock.patch.object(CHECKER, "evaluate", side_effect=eval_then_tamper_t0_on_disk):
                    self.assertEqual(
                        PINNER.main([str(t0_snap), "--gates", str(root / "benchmarks" / "t0-gates.yaml")]),
                        1,
                    )
            self.assertEqual(
                (root / "benchmarks" / "t0-gates.yaml").read_bytes(),
                gates_before_tamper_b,
            )
            csv_target.write_bytes(saved_csv_bytes)
            with mock.patch.object(PINNER, "load_checker", return_value=CHECKER):
                self.assertEqual(
                    PINNER.main([str(t0_snap), "--gates", str(root / "benchmarks" / "t0-gates.yaml")]),
                    0,
                )
            pinned_after_cfg = yaml.safe_load((root / "benchmarks" / "t0-gates.yaml").read_text(encoding="utf-8"))
            self.assertEqual(
                pinned_after_cfg["active_t0_baselines"]["xeon6226r-cpu"]["mini-local"]["evidence_sha256"],
                true_t0_ev_sha,
            )

            #    (c) resolve_t0_baseline_run(..., cand_manifest_override=...) does NOT reopen run.yaml
            #        even if run.yaml is replaced with a FIFO on disk!
            saved_cand_ry = (cand_snap / "run.yaml").read_bytes()
            (cand_snap / "run.yaml").unlink()
            os.mkfifo(cand_snap / "run.yaml")
            try:
                resolved_b = CHECKER.resolve_t0_baseline_run(
                    root,
                    cand_snap,
                    root / "benchmarks" / "t0-gates.yaml",
                    require_pinned=True,
                    cand_manifest_override=cand_snap_m,
                )
                self.assertEqual(resolved_b.resolve(), t0_snap.resolve())
            finally:
                (cand_snap / "run.yaml").unlink()
                (cand_snap / "run.yaml").write_bytes(saved_cand_ry)

            #    (d) Ctrl-C (KeyboardInterrupt) immediately after os.link creates .tmp.* dentry in
            #        _stage_temp_file_keep_fd cleans up .tmp.* (or retains .record_gates.txn if unlink fails):
            stage_intr_dir = pathlib.Path(tmp) / "stage-link-interrupt"
            stage_intr_dir.mkdir(parents=True, exist_ok=True)
            orig_os_link_intr = os.link
            orig_os_unlink_intr = os.unlink

            def link_tmp_then_ctrl_c(src: object, dst: object, *a: object, **kw: object) -> None:
                orig_os_link_intr(src, dst, *a, **kw)  # type: ignore[arg-type]
                if pathlib.Path(str(dst)).name.startswith(".tmp.gates.json."):
                    raise KeyboardInterrupt("simulated Ctrl-C right after staging os.link")

            with mock.patch("os.link", side_effect=link_tmp_then_ctrl_c):
                with self.assertRaises(KeyboardInterrupt):
                    RECORDER.commit_new_files_transaction(
                        [(stage_intr_dir / "gates.json", b"{}\n", 0o644)],
                        txn_dir=stage_intr_dir,
                    )
            self.assertEqual(list(stage_intr_dir.glob(".tmp.*")), [])
            self.assertFalse((stage_intr_dir / ".record_gates.txn").exists())

            def fail_tmp_unlink(p: object, *a: object, **kw: object) -> None:
                if pathlib.Path(str(p)).name.startswith(".tmp.gates.json."):
                    raise PermissionError("simulated EACCES unlinking .tmp during Ctrl-C")
                orig_os_unlink_intr(p, *a, **kw)  # type: ignore[arg-type]

            with (
                mock.patch("os.link", side_effect=link_tmp_then_ctrl_c),
                mock.patch("os.unlink", side_effect=fail_tmp_unlink),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    RECORDER.commit_new_files_transaction(
                        [(stage_intr_dir / "gates.json", b"{}\n", 0o644)],
                        txn_dir=stage_intr_dir,
                    )
            self.assertEqual(len(list(stage_intr_dir.glob(".tmp.gates.json.*"))), 1)
            self.assertTrue((stage_intr_dir / ".record_gates.txn").is_file())
            RECORDER.recover_uncommitted_gate_txn(stage_intr_dir)
            self.assertEqual(list(stage_intr_dir.glob(".tmp.*")), [])
            self.assertFalse((stage_intr_dir / ".record_gates.txn").exists())

            # 10) Round-39 regressions:
            #     (a) Post-commit .tmp.* unlink failure retains .record_gates.txn (while keeping
            #         committed gates.json intact!), and next recovery removes .tmp.* + .record_gates.txn:
            with mock.patch("os.unlink", side_effect=fail_tmp_unlink):
                RECORDER.commit_new_files_transaction(
                    [(stage_intr_dir / "gates.json", b'{"committed": true}\n', 0o644)],
                    txn_dir=stage_intr_dir,
                )
            self.assertTrue((stage_intr_dir / "gates.json").is_file())
            self.assertEqual(len(list(stage_intr_dir.glob(".tmp.gates.json.*"))), 1)
            self.assertTrue((stage_intr_dir / ".record_gates.txn").is_file())
            RECORDER.recover_uncommitted_gate_txn(stage_intr_dir)
            self.assertTrue((stage_intr_dir / "gates.json").is_file())
            self.assertEqual(list(stage_intr_dir.glob(".tmp.*")), [])
            self.assertFalse((stage_intr_dir / ".record_gates.txn").exists())
            shutil.rmtree(stage_intr_dir)

            #     (b) format_t0_baseline_pin(..., precomputed_evidence_sha256=...) writes exact digest
            #         without re-reading t0_dir from disk:
            with mock.patch.object(
                CHECKER,
                "compute_t0_evidence_sha256",
                side_effect=AssertionError("should not re-read T0"),
            ):
                pin_line = CHECKER.format_t0_baseline_pin(
                    t0_snap, "a" * 40, precomputed_evidence_sha256=true_t0_ev_sha
                )
            self.assertEqual(pin_line, f"{t0_snap.name} {true_t0_ev_sha} {'a' * 40}\n")

            #     (c) load_gates_config_dict and find_t0_baseline_run do NOT block on FIFOs:
            fifo_gates = pathlib.Path(tmp) / "fifo-gates.yaml"
            os.mkfifo(fifo_gates)
            with self.assertRaises(ValueError):
                CHECKER.load_gates_config_dict(fifo_gates, root)
            fifo_gates.unlink()

            fifo_cand_slot = sdir / "20261207T045000Z"
            fifo_cand_slot.mkdir(parents=True, exist_ok=True)
            os.mkfifo(fifo_cand_slot / "run.yaml")
            found_base = CHECKER.find_t0_baseline_run(
                root, "xeon6226r-cpu", "mini-local", T0_SHA
            )
            self.assertIsNotNone(found_base)
            shutil.rmtree(fifo_cand_slot)

            #     (d) publish_report.py rejects tampered report.md whose text does not match
            #         report rendered from gate-verified run.yaml + CSVs, and accepts the genuine one:
            pub_repo = pathlib.Path(tmp) / "pub-verify-repo"
            shutil.copytree(REPO_ROOT / "benchmarks", pub_repo / "benchmarks")
            shutil.copytree(REPO_ROOT / "pins", pub_repo / "pins")
            (pub_repo / "scripts").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(
                REPO_ROOT / "scripts" / "check_t0_gates.py",
                pub_repo / "scripts" / "check_t0_gates.py",
            )
            (pub_repo / "extern").mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "git",
                    "clone",
                    "-q",
                    "--local",
                    str(REPO_ROOT / "extern" / "pencil-rs"),
                    str(pub_repo / "extern" / "pencil-rs"),
                ],
                check=True,
            )
            (pub_repo / "result").mkdir(parents=True, exist_ok=True)
            pub_t0 = pub_repo / "data" / "results" / "xeon6226r-cpu" / "pencil-local" / "20261207T044000Z"
            write_eight_set_local_run(
                pub_repo,
                pub_t0,
                commit=T0_SHA,
                timestamp="2026-12-07T04:40:00Z",
            )
            self.assertEqual(report_run.main(["--run-dir", str(pub_t0)], root=pub_repo), 0)
            genuine_rep = (pub_t0 / "report.md").read_text(encoding="utf-8")
            (pub_t0 / "report.md").write_text(genuine_rep + "\n<!-- forged -->\n", encoding="utf-8")
            self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 1)
            (pub_t0 / "report.md").write_text(genuine_rep, encoding="utf-8")
            self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 0)

            #     (e) evaluate() pins candidate_dir once up front (replacing cand_snap with a symlink
            #         to t0_snap mid-evaluation CANNOT trick evaluate() into cand_parsed = base_parsed!):
            cand_alloc_bad = sdir / "20261207T043000Z"
            write_declared_suite_run(
                root,
                cand_alloc_bad,
                "mini-local",
                commit="d" * 40,
                elf_sha="7" * 64,
                timestamp="2026-12-07T04:30:00Z",
                paired_t0_dir=t0_snap,
                register_active_t0=False,
            )
            bad_g = json.loads((cand_alloc_bad / "gates.json").read_text(encoding="utf-8"))
            first_ckey = sorted(bad_g["cells"])[0]
            bad_g["cells"][first_ckey]["fwd_steady_by_rank"] = [9]
            bad_g["cells"][first_ckey]["fwd_steady_bytes_by_rank"] = [128]
            (cand_alloc_bad / "gates.json").write_text(
                json.dumps(bad_g, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            orig_check_comp = CHECKER.check_comparability
            moved_bad = sdir / "20261207T043000Z.moved"

            def swap_cand_to_base_during_comp(*ca: object, **ckw: object):
                if cand_alloc_bad.exists() and not cand_alloc_bad.is_symlink():
                    cand_alloc_bad.rename(moved_bad)
                    os.symlink(t0_snap, cand_alloc_bad)
                return orig_check_comp(*ca, **ckw)

            try:
                with mock.patch.object(
                    CHECKER, "check_comparability", side_effect=swap_cand_to_base_during_comp
                ):
                    rc_mid_sym, lines_mid_sym = CHECKER.evaluate(
                        root / "benchmarks" / "t0-gates.yaml",
                        t0_snap,
                        cand_alloc_bad,
                        t0_snap / "gates.json",
                        cand_alloc_bad / "gates.json",
                        repo_root=root,
                    )
                self.assertEqual(rc_mid_sym, 1, lines_mid_sym)
            finally:
                if cand_alloc_bad.is_symlink():
                    cand_alloc_bad.unlink()
                if moved_bad.exists():
                    moved_bad.rename(cand_alloc_bad)

            #     (f) T0 self-check reads run.yaml and gates.json AT MOST ONCE and records
            #         optional file presence/absence in out_candidate_optional_blobs:
            read_counts: dict[str, int] = {}
            orig_read_reg = CHECKER._read_regular_bytes_nofollow

            def counting_read_reg(p: pathlib.Path) -> bytes:
                rp = str(p.resolve()) if os.path.lexists(p) else str(p)
                read_counts[rp] = read_counts.get(rp, 0) + 1
                return orig_read_reg(p)

            self_blobs: dict[str, bytes] = {}
            self_opts: dict[str, bytes | None] = {}
            with mock.patch.object(
                CHECKER, "_read_regular_bytes_nofollow", side_effect=counting_read_reg
            ):
                rc_self_once, lines_self_once = CHECKER.evaluate(
                    pub_repo / "benchmarks" / "t0-gates.yaml",
                    pub_t0,
                    pub_t0,
                    pub_t0 / "gates.json",
                    pub_t0 / "gates.json",
                    repo_root=pub_repo,
                    out_candidate_blobs=self_blobs,
                    out_candidate_optional_blobs=self_opts,
                )
            self.assertEqual(rc_self_once, 0, lines_self_once)
            self.assertEqual(read_counts.get(str((pub_t0 / "run.yaml").resolve())), 1)
            self.assertEqual(read_counts.get(str((pub_t0 / "gates.json").resolve())), 1)
            self.assertIn("t0_baseline.txt", self_opts)
            self.assertIsNone(self_opts["t0_baseline.txt"])

            #     (g) publish_report.py atomically restores dest_page, INDEX.md, and HISTORY.md
            #         if gen_index --write fails after dest_page was written:
            pub_page = (
                pub_repo
                / "result"
                / "xeon6226r-cpu"
                / "pencil-local"
                / f"{T0_SHA[:12]}-timing-v2.md"
            )
            prev_page_b = pub_page.read_bytes()
            prev_idx_b = (pub_repo / "result" / "INDEX.md").read_bytes()
            prev_hist_b = (pub_repo / "result" / "HISTORY.md").read_bytes()
            shutil.rmtree(pub_repo / "result")

            def failing_render_index(*ra, **rkw):
                raise RuntimeError("simulated index rendering failure")

            with mock.patch.object(
                PUBLISHER, "render_index_and_history", side_effect=failing_render_index
            ):
                self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 1)
            self.assertFalse(pub_page.exists())
            self.assertFalse((pub_repo / "result" / "INDEX.md").exists())
            self.assertFalse((pub_repo / "result" / "HISTORY.md").exists())
            self.assertFalse((pub_repo / "result").exists())

            # Re-publish cleanly so baseline result/ exists for restoration tests:
            self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 0)
            self.assertEqual(pub_page.read_bytes(), prev_page_b)
            self.assertEqual((pub_repo / "result" / "INDEX.md").read_bytes(), prev_idx_b)
            self.assertEqual((pub_repo / "result" / "HISTORY.md").read_bytes(), prev_hist_b)

            #     (h) Mid-publication run.yaml or unexpected gate_waivers.yaml mutation NEVER writes
            #         to a redirected page path and rolls back dest_page + INDEX.md + HISTORY.md:
            orig_ry_bytes = (pub_t0 / "run.yaml").read_bytes()
            orig_render_idx = PUBLISHER.render_index_and_history
            redirected_page = (
                pub_repo
                / "result"
                / "xeon6226r-cpu"
                / "pencil-local"
                / "ffffffffffff-timing-v2.md"
            )

            def mutate_during_index(*ra, **rkw):
                res_pair = orig_render_idx(*ra, **rkw)
                mut_doc = yaml.safe_load(orig_ry_bytes.decode("utf-8"))
                mut_doc["library"]["commit"] = "f" * 40
                (pub_t0 / "run.yaml").write_text(
                    yaml.safe_dump(mut_doc, sort_keys=False), encoding="utf-8"
                )
                (pub_t0 / "gate_waivers.yaml").write_text(
                    "allow_newly_skipped: []\n", encoding="utf-8"
                )
                return res_pair

            try:
                with mock.patch.object(
                    PUBLISHER, "render_index_and_history", side_effect=mutate_during_index
                ):
                    self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 1)
                self.assertFalse(redirected_page.exists())
                self.assertEqual(pub_page.read_bytes(), prev_page_b)
                self.assertEqual((pub_repo / "result" / "INDEX.md").read_bytes(), prev_idx_b)
                self.assertEqual((pub_repo / "result" / "HISTORY.md").read_bytes(), prev_hist_b)
            finally:
                (pub_t0 / "run.yaml").write_bytes(orig_ry_bytes)
                (pub_t0 / "gate_waivers.yaml").unlink(missing_ok=True)

            #     (i) Shared target/publish_report.lock serializes concurrent publications
            #         and standalone scripts/gen_index.py --write:
            import fcntl as _fcntl

            shutil.copyfile(
                REPO_ROOT / "scripts" / "publish_report.py",
                pub_repo / "scripts" / "publish_report.py",
            )
            shutil.copyfile(
                REPO_ROOT / "scripts" / "gen_index.py",
                pub_repo / "scripts" / "gen_index.py",
            )
            gen_idx_mod = load_script_module("gen_index_wrapper", "scripts/gen_index.py")
            self.assertEqual(gen_idx_mod.main(["--write"], root=pub_repo), 0)
            lock_file = pub_repo / "target" / "publish_report.lock"
            self.assertTrue(lock_file.is_file())
            held_fd = os.open(str(lock_file), os.O_RDWR | os.O_NOFOLLOW)
            try:
                _fcntl.flock(held_fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                other_fd = os.open(str(lock_file), os.O_RDWR | os.O_NOFOLLOW)
                try:
                    with self.assertRaises(BlockingIOError):
                        _fcntl.flock(other_fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                finally:
                    os.close(other_fd)
            finally:
                _fcntl.flock(held_fd, _fcntl.LOCK_UN)
                os.close(held_fd)

            #     (j) Read-only result/ directory (0555) with writable INDEX.md (0644) and read-only
            #         HISTORY.md (0444) fails pre-staging BEFORE mutating ANY live file (skip if root):
            idx_p = pub_repo / "result" / "INDEX.md"
            hist_p = pub_repo / "result" / "HISTORY.md"
            os.chmod(hist_p, 0o444)
            try:
                # Writable result/ (0755) + read-only HISTORY.md (0444) succeeds atomically via os.replace:
                self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 0)
                os.chmod(hist_p, 0o444)
                if os.geteuid() != 0:
                    os.chmod(pub_repo / "result", 0o555)
                    try:
                        self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 1)
                        self.assertEqual(pub_page.read_bytes(), prev_page_b)
                        self.assertEqual(idx_p.read_bytes(), prev_idx_b)
                        self.assertEqual(hist_p.read_bytes(), prev_hist_b)
                    finally:
                        os.chmod(pub_repo / "result", 0o755)
            finally:
                if (pub_repo / "result").exists():
                    os.chmod(pub_repo / "result", 0o755)
                if hist_p.exists():
                    os.chmod(hist_p, 0o644)

            #     (k) Swapping a CSV in pub_t0 to a FIFO right after enforce_t0_gates returns
            #         NEVER blocks report_run.render (handled via _StagedDisplayRunDir) and
            #         triggers clean post-publish rejection + rollback:
            orig_enforce = PUBLISHER.enforce_t0_gates
            sample_csv_name = sorted(
                yaml.safe_load((pub_t0 / "run.yaml").read_text(encoding="utf-8"))["result_files"]
            )[0]
            orig_csv_b = (pub_t0 / sample_csv_name).read_bytes()

            def swap_csv_to_fifo_after_gate(*ea, **ekw):
                rc_e = orig_enforce(*ea, **ekw)
                if rc_e == 0:
                    (pub_t0 / sample_csv_name).unlink()
                    os.mkfifo(pub_t0 / sample_csv_name)
                return rc_e

            try:
                with mock.patch.object(
                    PUBLISHER, "enforce_t0_gates", side_effect=swap_csv_to_fifo_after_gate
                ):
                    self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 1)
                self.assertEqual(pub_page.read_bytes(), prev_page_b)
            finally:
                if os.path.lexists(pub_t0 / sample_csv_name):
                    (pub_t0 / sample_csv_name).unlink()
                (pub_t0 / sample_csv_name).write_bytes(orig_csv_b)

            #     (l) --disqualify-run refuses to delete a candidate run referenced by any published
            #         result/ page:
            cand_pub_guard = sdir / "20261207T045000Z"
            cand_guard_sha = "e" * 40
            write_declared_suite_run(
                root,
                cand_pub_guard,
                "mini-local",
                commit=cand_guard_sha,
                elf_sha="8" * 64,
                timestamp="2026-12-07T04:50:00Z",
                paired_t0_dir=t0_snap,
                register_active_t0=False,
            )
            ref_page_dir = root / "result" / "xeon6226r-cpu" / "mini-local"
            ref_page_dir.mkdir(parents=True, exist_ok=True)
            ref_page = ref_page_dir / f"{cand_guard_sha[:12]}-timing-v2.md"
            ref_page.write_text(
                f"<!-- generated from data/results/xeon6226r-cpu/mini-local/{cand_pub_guard.name}/report.md "
                "by scripts/publish_report.py; the report below is the source of truth -->\n\n# Guarded\n",
                encoding="utf-8",
            )
            try:
                self.assertEqual(
                    RUNNER.disqualify_recorded_candidate_run(
                        root,
                        CHECKER,
                        f"data/results/xeon6226r-cpu/mini-local/{cand_pub_guard.name}",
                        "noise",
                    ),
                    1,
                )
                self.assertTrue(cand_pub_guard.is_dir())
            finally:
                shutil.rmtree(root / "result", ignore_errors=True)
                self.assertEqual(
                    RUNNER.disqualify_recorded_candidate_run(
                        root,
                        CHECKER,
                        f"data/results/xeon6226r-cpu/mini-local/{cand_pub_guard.name}",
                        "noise",
                    ),
                    0,
                )
                self.assertFalse(cand_pub_guard.exists())

            #     (m) publish_report.py rejects any manifest whose page_path escapes result/:
            orig_pub_ry = (pub_t0 / "run.yaml").read_bytes()
            orig_pub_rep = (pub_t0 / "report.md").read_bytes()
            try:
                esc_doc = yaml.safe_load(orig_pub_ry.decode("utf-8"))
                esc_doc["library"]["version"] = "../../../../escaped-outside-result"
                (pub_t0 / "run.yaml").write_text(
                    yaml.safe_dump(esc_doc, sort_keys=False), encoding="utf-8"
                )
                self.assertEqual(
                    report_run.main(["--run-dir", str(pub_t0)], root=pub_repo), 0
                )
                self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 1)
                self.assertFalse((pub_repo / "escaped-outside-result.md").exists())
            finally:
                (pub_t0 / "run.yaml").write_bytes(orig_pub_ry)
                (pub_t0 / "report.md").write_bytes(orig_pub_rep)

            #     (n) Replacing result/ with a symlink to an outside directory mid-publication
            #         (even when INDEX.md did not exist initially) NEVER unlinks files in the
            #         symlink target because rollback uses pinned dir_fds and replaced_slots:
            outside_victim = pathlib.Path(tmp) / "outside-victim-dir"
            outside_victim.mkdir(parents=True, exist_ok=True)
            victim_idx = outside_victim / "INDEX.md"
            victim_idx.write_text("DO NOT DELETE VICTIM\n", encoding="utf-8")
            shutil.rmtree(pub_repo / "result")
            moved_res = pathlib.Path(tmp) / "moved-pub-result"

            def swap_result_to_symlink_during_index(*ra, **rkw):
                res_pair = orig_render_idx(*ra, **rkw)
                if (pub_repo / "result").exists() and not (pub_repo / "result").is_symlink():
                    (pub_repo / "result").rename(moved_res)
                    os.symlink(outside_victim, pub_repo / "result")
                return res_pair

            try:
                with mock.patch.object(
                    PUBLISHER,
                    "render_index_and_history",
                    side_effect=swap_result_to_symlink_during_index,
                ):
                    self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 1)
                self.assertTrue(victim_idx.is_file())
                self.assertEqual(
                    victim_idx.read_text(encoding="utf-8"), "DO NOT DELETE VICTIM\n"
                )
            finally:
                if (pub_repo / "result").is_symlink():
                    (pub_repo / "result").unlink()
                shutil.rmtree(moved_res, ignore_errors=True)
                self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 0)

            #     (o) scripts/gen_index.py rejects --write combined with --check or --fail-on-stale:
            for bad_combo in (["--write", "--check"], ["--write", "--fail-on-stale"]):
                with self.assertRaises(SystemExit) as cm_gi:
                    gen_idx_mod.main(bad_combo, root=pub_repo)
                self.assertEqual(cm_gi.exception.code, 2)

            #     (p) Both scripts/gen_index.py --write and scripts/publish_report.py reject
            #         result/ when result itself is a symlink to another directory inside repo:
            real_res_bak = pub_repo / "result.real_bak"
            intra_target = pub_repo / "intra_symlink_target"
            intra_target.mkdir(parents=True, exist_ok=True)
            (pub_repo / "result").rename(real_res_bak)
            os.symlink(intra_target, pub_repo / "result")
            try:
                self.assertEqual(gen_idx_mod.main(["--write"], root=pub_repo), 1)
                self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 1)
                self.assertFalse((intra_target / "INDEX.md").exists())
                self.assertFalse((intra_target / "HISTORY.md").exists())
            finally:
                if (pub_repo / "result").is_symlink():
                    (pub_repo / "result").unlink()
                real_res_bak.rename(pub_repo / "result")
                shutil.rmtree(intra_target, ignore_errors=True)

            #     (q) Swapping run.yaml to a FIFO right after enforce_t0_gates returns NEVER
            #         blocks render_index_and_history and triggers clean rollback:
            orig_ry_b_fifo = (pub_t0 / "run.yaml").read_bytes()

            def swap_manifest_to_fifo_after_gate(*ea, **ekw):
                rc_e = orig_enforce(*ea, **ekw)
                if rc_e == 0:
                    (pub_t0 / "run.yaml").unlink()
                    os.mkfifo(pub_t0 / "run.yaml")
                return rc_e

            try:
                with mock.patch.object(
                    PUBLISHER,
                    "enforce_t0_gates",
                    side_effect=swap_manifest_to_fifo_after_gate,
                ):
                    self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 1)
                self.assertEqual(pub_page.read_bytes(), prev_page_b)
            finally:
                if os.path.lexists(pub_t0 / "run.yaml"):
                    (pub_t0 / "run.yaml").unlink()
                (pub_t0 / "run.yaml").write_bytes(orig_ry_b_fifo)

            #     (r) _find_referencing_published_page detects referencing pages and rejects
            #         symlinked result/ (shared by manual and automatic candidate cleanup):
            found_ref_page = RUNNER._find_referencing_published_page(
                pub_repo,
                CHECKER,
                pub_t0.resolve(),
                "data/results/xeon6226r-cpu/pencil-local/20261207T044000Z",
            )
            self.assertIsNotNone(found_ref_page)

            #     (s) Rollback checks inode ownership before restoring .bak over an existing
            #         output (does not overwrite a foreign replacement inode):
            def foreign_replace_then_fail(*ra, **rkw):
                foreign_tmp = pub_page.parent / ".foreign-replace.tmp"
                foreign_tmp.write_bytes(b"FOREIGN CONCURRENT PAGE\n")
                os.replace(foreign_tmp, pub_page)
                raise RuntimeError("abort after foreign page replacement")

            try:
                with mock.patch.object(
                    PUBLISHER,
                    "render_index_and_history",
                    side_effect=foreign_replace_then_fail,
                ):
                    self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 1)
                self.assertEqual(pub_page.read_bytes(), b"FOREIGN CONCURRENT PAGE\n")
            finally:
                self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 0)
                self.assertEqual(pub_page.read_bytes(), prev_page_b)

            #     (t) write_index_and_history_locked (gen_index.py --write) detects concurrent
            #         result/ directory replacement before committing and returns 1:
            swapped_old_res = pub_repo / "result.swapped_old"

            def swap_result_dir_during_standalone_index(*ra, **rkw):
                pair = orig_render_idx(*ra, **rkw)
                (pub_repo / "result").rename(swapped_old_res)
                (pub_repo / "result").mkdir(parents=True, exist_ok=True)
                return pair

            pub_sub_mod = gen_idx_mod._load_publish_report(pub_repo)
            try:
                with mock.patch.object(
                    gen_idx_mod, "_load_publish_report", return_value=pub_sub_mod
                ), mock.patch.object(
                    pub_sub_mod,
                    "render_index_and_history",
                    side_effect=swap_result_dir_during_standalone_index,
                ):
                    self.assertEqual(gen_idx_mod.main(["--write"], root=pub_repo), 1)
                self.assertFalse((pub_repo / "result" / "INDEX.md").exists())
            finally:
                shutil.rmtree(pub_repo / "result", ignore_errors=True)
                if swapped_old_res.exists():
                    swapped_old_res.rename(pub_repo / "result")

            #     (u) Transient disappearance of run.yaml during toolkit_gen_index.collect()
            #         (reappearing before post-check) is rejected because dest_page is missing
            #         or unattributed in the collected index:
            orig_gi_collect = PUBLISHER.toolkit_gen_index.collect
            transient_ry_bak = pub_t0 / ".transient_ry.bak"

            def transient_hide_manifest_during_collect():
                (pub_t0 / "run.yaml").rename(transient_ry_bak)
                try:
                    return orig_gi_collect()
                finally:
                    transient_ry_bak.rename(pub_t0 / "run.yaml")

            with mock.patch.object(
                PUBLISHER.toolkit_gen_index,
                "collect",
                side_effect=transient_hide_manifest_during_collect,
            ):
                self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 1)
            self.assertEqual(pub_page.read_bytes(), prev_page_b)

            #     (v) Replacing benchmarks/profiles.yaml with a FIFO never blocks gen_index --write
            #         or publish_report.py:
            prof_yaml = pub_repo / "benchmarks" / "profiles.yaml"
            orig_prof_b = prof_yaml.read_bytes()
            prof_yaml.unlink()
            os.mkfifo(prof_yaml)
            try:
                self.assertEqual(gen_idx_mod.main(["--write"], root=pub_repo), 1)
                self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 1)
            finally:
                prof_yaml.unlink()
                prof_yaml.write_bytes(orig_prof_b)

            #     (w) renameat2 CAS detects concurrent editor save between initial read and
            #         install (both in-place / replaced existing INDEX.md and newly created INDEX.md)
            #         and preserves the editor's bytes without overwriting:
            def concurrent_editor_save_existing(*ra, **rkw):
                pair = orig_render_idx(*ra, **rkw)
                (pub_repo / "result" / "INDEX.md").write_bytes(
                    b"EDITOR SAVED IN PLACE\n"
                )
                return pair

            try:
                with mock.patch.object(
                    PUBLISHER,
                    "render_index_and_history",
                    side_effect=concurrent_editor_save_existing,
                ):
                    self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 1)
                self.assertEqual(
                    (pub_repo / "result" / "INDEX.md").read_bytes(),
                    b"EDITOR SAVED IN PLACE\n",
                )
            finally:
                self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 0)

            (pub_repo / "result" / "INDEX.md").unlink()

            def concurrent_editor_create_new(*ra, **rkw):
                pair = orig_render_idx(*ra, **rkw)
                (pub_repo / "result" / "INDEX.md").write_bytes(
                    b"EDITOR CREATED NEW INDEX\n"
                )
                return pair

            try:
                with mock.patch.object(
                    PUBLISHER,
                    "render_index_and_history",
                    side_effect=concurrent_editor_create_new,
                ):
                    self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 1)
                self.assertEqual(
                    (pub_repo / "result" / "INDEX.md").read_bytes(),
                    b"EDITOR CREATED NEW INDEX\n",
                )
            finally:
                self.assertEqual(PUBLISHER.main([str(pub_t0)], root=pub_repo), 0)

            #     (x) Mutating paired T0 baseline's gates.json mid-publication of a non-T0
            #         candidate run triggers post-publish detection and rolls back candidate page:
            subprocess.run(["git", "-C", str(pub_repo), "init", "-q"], check=True)
            subprocess.run(
                ["git", "-C", str(pub_repo), "checkout", "-q", "-B", "main"], check=True
            )
            subprocess.run(
                ["git", "-C", str(pub_repo), "config", "user.email", "t@example.com"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(pub_repo), "config", "user.name", "Test"], check=True
            )
            subprocess.run(
                ["git", "-C", str(pub_repo), "add", "benchmarks", "pins", "scripts"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(pub_repo), "commit", "-q", "-m", "h0 pub_repo"],
                check=True,
            )
            h0_pub = (
                subprocess.check_output(
                    ["git", "-C", str(pub_repo), "rev-parse", "HEAD"], text=True
                )
                .strip()
            )
            shutil.rmtree(pub_t0)
            write_eight_set_local_run(
                pub_repo,
                pub_t0,
                commit=T0_SHA,
                timestamp="2026-12-07T04:40:00Z",
                harness_commit=h0_pub,
            )
            self.assertEqual(
                report_run.main(["--run-dir", str(pub_t0)], root=pub_repo), 0
            )
            self.assertEqual(
                PINNER.main(
                    [
                        str(pub_t0),
                        "--gates",
                        str(pub_repo / "benchmarks" / "t0-gates.yaml"),
                    ]
                ),
                0,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(pub_repo),
                    "add",
                    "benchmarks",
                    "pins",
                    "scripts",
                    "data",
                    "result",
                ],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(pub_repo), "commit", "-q", "-m", "init pub_repo main"],
                env={
                    **os.environ,
                    "GIT_AUTHOR_DATE": "2026-12-07T04:45:00Z",
                    "GIT_COMMITTER_DATE": "2026-12-07T04:45:00Z",
                },
                check=True,
            )
            pub_head_sha = (
                subprocess.check_output(
                    ["git", "-C", str(pub_repo), "rev-parse", "HEAD"], text=True
                )
                .strip()
            )
            cand_commit_pub = (
                subprocess.check_output(
                    [
                        "git",
                        "-C",
                        str(pub_repo / "extern" / "pencil-rs"),
                        "rev-parse",
                        "HEAD",
                    ],
                    text=True,
                )
                .strip()
            )
            if cand_commit_pub == T0_SHA:
                # Create a dummy local commit in pub_repo/extern/pencil-rs so validate_run check_git passes
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(pub_repo / "extern" / "pencil-rs"),
                        "config",
                        "user.email",
                        "t@example.com",
                    ],
                    check=True,
                )
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(pub_repo / "extern" / "pencil-rs"),
                        "config",
                        "user.name",
                        "Test",
                    ],
                    check=True,
                )
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(pub_repo / "extern" / "pencil-rs"),
                        "commit",
                        "--allow-empty",
                        "-q",
                        "-m",
                        "post-T0 candidate",
                    ],
                    check=True,
                )
                cand_commit_pub = (
                    subprocess.check_output(
                        [
                            "git",
                            "-C",
                            str(pub_repo / "extern" / "pencil-rs"),
                            "rev-parse",
                            "HEAD",
                        ],
                        text=True,
                    )
                    .strip()
                )
            pub_cand = (
                pub_repo
                / "data"
                / "results"
                / "xeon6226r-cpu"
                / "pencil-local"
                / "20261207T045500Z"
            )
            write_eight_set_local_run(
                pub_repo,
                pub_cand,
                commit=cand_commit_pub,
                elf_sha="9" * 64,
                timestamp="2026-12-07T04:55:00Z",
                harness_commit=pub_head_sha,
                paired_t0_dir=pub_t0,
                t0_registration_commit=pub_head_sha,
                register_active_t0=False,
            )
            self.assertEqual(
                report_run.main(["--run-dir", str(pub_cand)], root=pub_repo), 0
            )
            orig_t0_gates_b = (pub_t0 / "gates.json").read_bytes()
            cand_pub_page = (
                pub_repo
                / "result"
                / "xeon6226r-cpu"
                / "pencil-local"
                / f"{cand_commit_pub[:12]}-timing-v2.md"
            )

            def tamper_t0_during_cand_index(*ra, **rkw):
                pair = orig_render_idx(*ra, **rkw)
                (pub_t0 / "gates.json").write_bytes(orig_t0_gates_b + b"\n")
                return pair

            try:
                with mock.patch.object(
                    PUBLISHER,
                    "render_index_and_history",
                    side_effect=tamper_t0_during_cand_index,
                ):
                    self.assertEqual(PUBLISHER.main([str(pub_cand)], root=pub_repo), 1)
                self.assertFalse(cand_pub_page.exists())
            finally:
                (pub_t0 / "gates.json").write_bytes(orig_t0_gates_b)
            self.assertEqual(PUBLISHER.main([str(pub_cand)], root=pub_repo), 0)
            self.assertTrue(cand_pub_page.is_file())

            #     (y) Symlinked benchmarks/suites or pins/pencil-rs.rev is rejected before
            #         Descriptor.resolve() dereferences it:
            suites_real = pub_repo / "benchmarks" / "suites.real_bak"
            (pub_repo / "benchmarks" / "suites").rename(suites_real)
            os.symlink(suites_real, pub_repo / "benchmarks" / "suites")
            try:
                self.assertEqual(gen_idx_mod.main(["--write"], root=pub_repo), 1)
            finally:
                (pub_repo / "benchmarks" / "suites").unlink()
                suites_real.rename(pub_repo / "benchmarks" / "suites")

            pin_real = pub_repo / "pins" / "pencil-rs.rev.real_bak"
            (pub_repo / "pins" / "pencil-rs.rev").rename(pin_real)
            os.symlink(pin_real, pub_repo / "pins" / "pencil-rs.rev")
            try:
                self.assertEqual(gen_idx_mod.main(["--write"], root=pub_repo), 1)
            finally:
                (pub_repo / "pins" / "pencil-rs.rev").unlink()
                pin_real.rename(pub_repo / "pins" / "pencil-rs.rev")

            #     (z) _nofollow_toolkit_io_guard wraps report_run.recorded_declaration so a FIFO
            #         at suite_path(historical_id) fails immediately without blocking:
            d_obj = PUBLISHER._set_root_nofollow(pub_repo, CHECKER)
            fifo_hist_suite = pub_repo / "benchmarks" / "suites" / "legacy-fifo-suite.yaml"
            os.mkfifo(fifo_hist_suite)
            try:
                with PUBLISHER._nofollow_toolkit_io_guard(pub_repo, CHECKER):
                    with self.assertRaises(OSError):
                        PUBLISHER.toolkit_report_run.recorded_declaration(
                            d_obj,
                            {
                                "suite_id": "legacy-fifo-suite",
                                "suite_sha256": "a" * 64,
                            },
                        )
            finally:
                fifo_hist_suite.unlink()

            #     (aa) pin_active_t0.py rejects a valid T0 copy outside canonical
            #          data/results/<profile>/<suite>/<run>:
            noncanonical_t0 = pathlib.Path(tmp) / "backup-t0-copy" / pub_t0.name
            shutil.copytree(pub_t0, noncanonical_t0)
            before_gates_b = (pub_repo / "benchmarks" / "t0-gates.yaml").read_bytes()
            self.assertEqual(
                PINNER.main(
                    [
                        str(noncanonical_t0),
                        "--gates",
                        str(pub_repo / "benchmarks" / "t0-gates.yaml"),
                    ]
                ),
                1,
            )
            self.assertEqual(
                (pub_repo / "benchmarks" / "t0-gates.yaml").read_bytes(),
                before_gates_b,
            )

            #     (ab) Zero leftover .new.* / .bak.* temp files after EEXIST/rollback, AND
            #          multi-way concurrent editor saves during rollback preserve BOTH the
            #          newest save at sbname and the earlier save as *.preserved-external.*:
            leftover_tmps = [
                p.name
                for p in (pub_repo / "result").iterdir()
                if ".new." in p.name or ".bak." in p.name
            ]
            self.assertEqual(leftover_tmps, [])

            rb_dir = pathlib.Path(tmp) / "cas-multi-save-dir"
            rb_dir.mkdir(parents=True, exist_ok=True)
            rb_dfd = os.open(str(rb_dir), os.O_RDONLY | os.O_DIRECTORY)
            try:
                (rb_dir / "page.md").write_bytes(b"ORIG\n")
                pstate_rb = PUBLISHER._read_regular_with_stat_at_dfd(rb_dfd, "page.md")
                assert pstate_rb is not None
                bak_rb = PUBLISHER._stage_temp_bytes_at_dfd(
                    rb_dfd, "page.md", pstate_rb[0], "bak"
                )
                new_rb, new_rb_di = PUBLISHER._stage_temp_bytes_at_dfd(
                    rb_dfd, "page.md", b"OUR_NEW\n", "new"
                )
                PUBLISHER._atomic_cas_install_at_dfd(
                    rb_dfd, "page.md", new_rb, new_rb_di, b"OUR_NEW\n", pstate_rb
                )
                # External editor save #1 arrives after our install:
                ext1_tmp = rb_dir / ".ext1"
                ext1_tmp.write_bytes(b"EDITOR_SAVE_1\n")
                os.replace(ext1_tmp, rb_dir / "page.md")

                orig_ren2 = PUBLISHER._renameat2_dfd
                exchange_calls = 0

                def inject_second_editor_save(s_dfd, src_a, d_dfd, dst_a, fl_a):
                    nonlocal exchange_calls
                    orig_ren2(s_dfd, src_a, d_dfd, dst_a, fl_a)
                    if fl_a == PUBLISHER._RENAME_EXCHANGE:
                        exchange_calls += 1
                        if exchange_calls == 1:
                            # External editor save #2 lands right after first rollback exchange!
                            ext2_tmp = rb_dir / ".ext2"
                            ext2_tmp.write_bytes(b"EDITOR_SAVE_2\n")
                            os.replace(ext2_tmp, rb_dir / "page.md")

                with mock.patch.object(
                    PUBLISHER,
                    "_renameat2_dfd",
                    side_effect=inject_second_editor_save,
                ):
                    PUBLISHER._atomic_cas_rollback_at_dfd(
                        rb_dfd,
                        "page.md",
                        new_rb_di,
                        b"OUR_NEW\n",
                        pstate_rb,
                        bak_rb,
                    )
                self.assertEqual((rb_dir / "page.md").read_bytes(), b"EDITOR_SAVE_2\n")
                preserved = list(rb_dir.glob("page.md.preserved-external.*"))
                self.assertEqual(len(preserved), 1)
                self.assertEqual(preserved[0].read_bytes(), b"EDITOR_SAVE_1\n")
            finally:
                os.close(rb_dfd)

            #     (ac) pin_active_t0.py holds target/pin_active_t0.lock AND rejects an outside
            #          backup copy even when an untracked symlink sits at canonical data/results/...:
            pin_lock_p = pub_repo / "target" / "pin_active_t0.lock"
            self.assertTrue(pin_lock_p.is_file())
            backup_named = pathlib.Path(tmp) / "backup-t0-copy-2" / "20261207T045900Z"
            shutil.copytree(pub_t0, backup_named)
            canonical_sym = pub_t0.parent / "20261207T045900Z"
            os.symlink(backup_named, canonical_sym)
            try:
                self.assertEqual(
                    PINNER.main(
                        [
                            str(backup_named),
                            "--gates",
                            str(pub_repo / "benchmarks" / "t0-gates.yaml"),
                        ]
                    ),
                    1,
                )
            finally:
                if canonical_sym.is_symlink():
                    canonical_sym.unlink()

            #     (ad) Mutating or disqualifying premeasurement-pairings.jsonl mid-publication
            #          triggers final pre-commit rejection + rollback of candidate page:
            cand_ledger = pub_cand.parent / "premeasurement-pairings.jsonl"
            orig_cledger_b = cand_ledger.read_bytes()
            cand_pub_page.unlink(missing_ok=True)

            def disqualify_in_ledger_during_index(*ra, **rkw):
                pair = orig_render_idx(*ra, **rkw)
                first_obj = json.loads(
                    orig_cledger_b.decode("utf-8").splitlines()[0]
                )
                disq_line = (
                    json.dumps(
                        {
                            "intent_id": first_obj["intent_id"],
                            "phase": "disqualified",
                            "disqualified_at": "2026-12-07T04:56:00+00:00",
                            "candidate_run": pub_cand.name,
                            "reason": "late_noise",
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                cand_ledger.write_bytes(orig_cledger_b + disq_line.encode("utf-8"))
                return pair

            try:
                with mock.patch.object(
                    PUBLISHER,
                    "render_index_and_history",
                    side_effect=disqualify_in_ledger_during_index,
                ):
                    self.assertEqual(PUBLISHER.main([str(pub_cand)], root=pub_repo), 1)
                self.assertFalse(cand_pub_page.exists())
            finally:
                cand_ledger.write_bytes(orig_cledger_b)
            self.assertEqual(PUBLISHER.main([str(pub_cand)], root=pub_repo), 0)
            self.assertTrue(cand_pub_page.is_file())

            #     (ae) safe_recorded_declaration parses verified cur_bytes directly without
            #          re-opening the suite file a second time:
            hist_sp = pub_repo / "benchmarks" / "suites" / "pencil-local.yaml"
            hist_sp_sha = hashlib.sha256(hist_sp.read_bytes()).hexdigest()
            sp_byte_reads = 0
            orig_rb_nf = CHECKER._read_regular_bytes_nofollow
            orig_ru_nf = CHECKER._read_regular_utf8_nofollow

            def count_rb_nf(p_arg):
                nonlocal sp_byte_reads
                if pathlib.Path(p_arg).name == "pencil-local.yaml":
                    sp_byte_reads += 1
                return orig_rb_nf(p_arg)

            def forbid_utf8_reopen(p_arg):
                if pathlib.Path(p_arg).name == "pencil-local.yaml":
                    raise AssertionError("unexpected second open of suite YAML")
                return orig_ru_nf(p_arg)

            with mock.patch.object(
                CHECKER, "_read_regular_bytes_nofollow", side_effect=count_rb_nf
            ), mock.patch.object(
                CHECKER, "_read_regular_utf8_nofollow", side_effect=forbid_utf8_reopen
            ), PUBLISHER._nofollow_toolkit_io_guard(pub_repo, CHECKER):
                got_decl = PUBLISHER.toolkit_report_run.recorded_declaration(
                    d_obj,
                    {"suite_id": "pencil-local", "suite_sha256": hist_sp_sha},
                )
            self.assertIsInstance(got_decl, dict)
            self.assertEqual(sp_byte_reads, 1)

            #     (af) In-place (O_TRUNC, same inode!) external editor save onto our inode
            #          between two RENAME_EXCHANGE calls is preserved at sbname (never unlinked!):
            ip_dir = pathlib.Path(tmp) / "cas-inplace-save-dir"
            ip_dir.mkdir(parents=True, exist_ok=True)
            ip_dfd = os.open(str(ip_dir), os.O_RDONLY | os.O_DIRECTORY)
            try:
                (ip_dir / "page.md").write_bytes(b"ORIG\n")
                pstate_ip = PUBLISHER._read_regular_with_stat_at_dfd(ip_dfd, "page.md")
                assert pstate_ip is not None
                bak_ip = PUBLISHER._stage_temp_bytes_at_dfd(
                    ip_dfd, "page.md", pstate_ip[0], "bak"
                )
                new_ip, new_ip_di = PUBLISHER._stage_temp_bytes_at_dfd(
                    ip_dfd, "page.md", b"OUR_NEW\n", "new"
                )
                PUBLISHER._atomic_cas_install_at_dfd(
                    ip_dfd, "page.md", new_ip, new_ip_di, b"OUR_NEW\n", pstate_ip
                )
                # External editor save #1 (new inode):
                ext_ip1 = ip_dir / ".ext_ip1"
                ext_ip1.write_bytes(b"EDITOR_SAVE_1\n")
                os.replace(ext_ip1, ip_dir / "page.md")

                orig_ren2_ip = PUBLISHER._renameat2_dfd
                ip_ex_calls = 0

                def inject_inplace_second_save(s_dfd, src_a, d_dfd, dst_a, fl_a):
                    nonlocal ip_ex_calls
                    orig_ren2_ip(s_dfd, src_a, d_dfd, dst_a, fl_a)
                    if fl_a == PUBLISHER._RENAME_EXCHANGE:
                        ip_ex_calls += 1
                        if ip_ex_calls == 1:
                            # External editor save #2 writes IN-PLACE (O_TRUNC) onto bak_di at page.md!
                            with (ip_dir / "page.md").open("wb") as wf:
                                wf.write(b"EDITOR_IN_PLACE_SAVE_2\n")

                with mock.patch.object(
                    PUBLISHER,
                    "_renameat2_dfd",
                    side_effect=inject_inplace_second_save,
                ):
                    PUBLISHER._atomic_cas_rollback_at_dfd(
                        ip_dfd,
                        "page.md",
                        new_ip_di,
                        b"OUR_NEW\n",
                        pstate_ip,
                        bak_ip,
                    )
                self.assertEqual(
                    (ip_dir / "page.md").read_bytes(), b"EDITOR_IN_PLACE_SAVE_2\n"
                )
                pres_ip = list(ip_dir.glob("page.md.preserved-external.*"))
                self.assertEqual(len(pres_ip), 1)
                self.assertEqual(pres_ip[0].read_bytes(), b"EDITOR_SAVE_1\n")
            finally:
                os.close(ip_dfd)

            #     (ag) pin_active_t0.py reverts RENAME_EXCHANGE if t0-gates.yaml was swapped
            #          to a FIFO after evaluate() (never leaves rejected registration on disk):
            import stat as _stat

            gates_p = pub_repo / "benchmarks" / "t0-gates.yaml"
            saved_gy_b = gates_p.read_bytes()
            orig_eval_ag = CHECKER.evaluate

            def eval_then_swap_gates_to_fifo(*ea, **ekw):
                res_ev = orig_eval_ag(*ea, **ekw)
                gates_p.unlink()
                os.mkfifo(gates_p)
                return res_ev

            try:
                with mock.patch.object(
                    PINNER, "load_checker", return_value=CHECKER
                ), mock.patch.object(
                    CHECKER, "evaluate", side_effect=eval_then_swap_gates_to_fifo
                ):
                    self.assertEqual(
                        PINNER.main([str(pub_t0), "--gates", str(gates_p)]), 1
                    )
                self.assertTrue(_stat.S_ISFIFO(os.lstat(gates_p).st_mode))
            finally:
                if os.path.lexists(gates_p):
                    gates_p.unlink()
                gates_p.write_bytes(saved_gy_b)

            #     (ah) Appending malformed "{}\n" to premeasurement-pairings.jsonl mid-publication
            #          is rejected by CI-equivalent validate_pairing_ledger_state_machine:
            cand_pub_page.unlink(missing_ok=True)

            def append_empty_obj_during_index(*ra, **rkw):
                pair = orig_render_idx(*ra, **rkw)
                cand_ledger.write_bytes(orig_cledger_b + b"{}\n")
                return pair

            try:
                with mock.patch.object(
                    PUBLISHER,
                    "render_index_and_history",
                    side_effect=append_empty_obj_during_index,
                ):
                    self.assertEqual(PUBLISHER.main([str(pub_cand)], root=pub_repo), 1)
                self.assertFalse(cand_pub_page.exists())
            finally:
                cand_ledger.write_bytes(orig_cledger_b)

            #     (ai) Mutating dest_page DURING the pre-commit ledger check is caught by the
            #          final result/ output re-confirmation right before committed_ok = True:
            pub_checker_inst = PUBLISHER.load_gate_checker(pub_repo)
            orig_vppw = pub_checker_inst.verify_premeasurement_pairing_witnesses

            def mutate_page_during_ledger_check(*va, **vkw):
                orig_vppw(*va, **vkw)
                if cand_pub_page.exists():
                    cand_pub_page.write_bytes(b"MUTATED DURING LEDGER CHECK\n")

            def force_ledger_recheck_and_render(*ra, **rkw):
                pair = orig_render_idx(*ra, **rkw)
                # Append a valid open started row so len(post_lbytes) > len(pre_lbytes) runs vppw
                valid_open_line = (
                    json.dumps(
                        {
                            "intent_id": "concurrent_valid_open_999",
                            "phase": "started",
                            "recorded_at": "2026-12-07T04:57:00+00:00",
                            "candidate_commit": cand_commit_pub,
                            "t0_run": pub_t0.name,
                            "t0_evidence_sha256": CHECKER.compute_t0_evidence_sha256(
                                pub_t0
                            ),
                            "t0_registration_commit": pub_head_sha,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                cand_ledger.write_bytes(
                    orig_cledger_b + valid_open_line.encode("utf-8")
                )
                return pair

            try:
                with mock.patch.object(
                    PUBLISHER, "load_gate_checker", return_value=pub_checker_inst
                ), mock.patch.object(
                    pub_checker_inst,
                    "verify_premeasurement_pairing_witnesses",
                    side_effect=mutate_page_during_ledger_check,
                ), mock.patch.object(
                    PUBLISHER,
                    "render_index_and_history",
                    side_effect=force_ledger_recheck_and_render,
                ):
                    self.assertEqual(PUBLISHER.main([str(pub_cand)], root=pub_repo), 1)
                self.assertEqual(
                    cand_pub_page.read_bytes(), b"MUTATED DURING LEDGER CHECK\n"
                )
            finally:
                cand_ledger.write_bytes(orig_cledger_b)
                cand_pub_page.unlink(missing_ok=True)
            self.assertEqual(PUBLISHER.main([str(pub_cand)], root=pub_repo), 0)
            self.assertTrue(cand_pub_page.is_file())

            #     (aj) Holding an open writable FD on a target output (or t0-gates.yaml) BEFORE
            #          RENAME_EXCHANGE causes F_SETLEASE (F_WRLCK) to reject with EAGAIN and
            #          revert the open inode back onto sbname without unlinking it:
            lease_dir = pathlib.Path(tmp) / "cas-open-writer-lease-dir"
            lease_dir.mkdir(parents=True, exist_ok=True)
            lease_dfd = os.open(str(lease_dir), os.O_RDONLY | os.O_DIRECTORY)
            try:
                lease_target = lease_dir / "page.md"
                lease_target.write_bytes(b"ORIG_BEFORE_OPEN_WRITER\n")
                pstate_lw = PUBLISHER._read_regular_with_stat_at_dfd(
                    lease_dfd, "page.md"
                )
                assert pstate_lw is not None
                new_lw, new_lw_di = PUBLISHER._stage_temp_bytes_at_dfd(
                    lease_dfd, "page.md", b"OUR_NEW_LW\n", "new"
                )
                with lease_target.open("r+b") as open_writer:
                    writer_ino = os.fstat(open_writer.fileno()).st_ino
                    with self.assertRaises(OSError) as lw_exc:
                        PUBLISHER._atomic_cas_install_at_dfd(
                            lease_dfd,
                            "page.md",
                            new_lw,
                            new_lw_di,
                            b"OUR_NEW_LW\n",
                            pstate_lw,
                        )
                    self.assertEqual(lw_exc.exception.errno, errno.EAGAIN)
                    self.assertEqual(os.lstat(lease_target).st_ino, writer_ino)
                    open_writer.seek(0)
                    open_writer.truncate()
                    open_writer.write(b"LATE_FLUSH_ON_LIVE_INODE\n")
                    open_writer.flush()
                self.assertEqual(
                    lease_target.read_bytes(), b"LATE_FLUSH_ON_LIVE_INODE\n"
                )
                self.assertEqual(
                    [p.name for p in lease_dir.iterdir() if p.name != "page.md"], []
                )
            finally:
                os.close(lease_dfd)

            saved_gy_aj = gates_p.read_bytes()
            with gates_p.open("r+b") as open_gates_writer:
                gw_ino = os.fstat(open_gates_writer.fileno()).st_ino
                self.assertEqual(
                    PINNER.main([str(pub_t0), "--gates", str(gates_p)]), 1
                )
                self.assertEqual(os.lstat(gates_p).st_ino, gw_ino)
            self.assertEqual(gates_p.read_bytes(), saved_gy_aj)

            #     (ak) Deleting or modifying ANOTHER published .md page under result/ between
            #          render_index_and_history and commit is detected and rolled back:
            other_pub_pages = [
                p
                for p in (pub_repo / "result").rglob("*.md")
                if p.resolve() != cand_pub_page.resolve()
                and p.name not in ("INDEX.md", "HISTORY.md")
            ]
            self.assertGreaterEqual(len(other_pub_pages), 1)
            sibling_t0_page = other_pub_pages[0]
            saved_sibling_b = sibling_t0_page.read_bytes()
            cand_pub_page.unlink(missing_ok=True)
            saved_idx_ak = (pub_repo / "result" / "INDEX.md").read_bytes()
            saved_hist_ak = (pub_repo / "result" / "HISTORY.md").read_bytes()

            def delete_other_page_after_render(*ra, **rkw):
                pair = orig_render_idx(*ra, **rkw)
                sibling_t0_page.unlink()
                return pair

            try:
                with mock.patch.object(
                    PUBLISHER,
                    "render_index_and_history",
                    side_effect=delete_other_page_after_render,
                ):
                    self.assertEqual(PUBLISHER.main([str(pub_cand)], root=pub_repo), 1)
                self.assertFalse(cand_pub_page.exists())
                self.assertEqual(
                    (pub_repo / "result" / "INDEX.md").read_bytes(), saved_idx_ak
                )
                self.assertEqual(
                    (pub_repo / "result" / "HISTORY.md").read_bytes(), saved_hist_ak
                )
            finally:
                sibling_t0_page.write_bytes(saved_sibling_b)

            #     (al) Appending syntactically valid started + completed rows for another intent
            #          referencing either (1) a missing candidate_run directory OR (2) an on-disk
            #          candidate_run directory that fails T0 gates is rejected and rolled back:
            import contextlib as _ctxlib
            import io as _io

            def append_missing_completed_run_during_render(*ra, **rkw):
                pair = orig_render_idx(*ra, **rkw)
                t0_ev_al = CHECKER.compute_t0_evidence_sha256(pub_t0)
                fake_started = (
                    json.dumps(
                        {
                            "intent_id": "forged_other_intent_777",
                            "phase": "started",
                            "recorded_at": "2026-12-07T04:57:00+00:00",
                            "candidate_commit": cand_commit_pub,
                            "t0_run": pub_t0.name,
                            "t0_evidence_sha256": t0_ev_al,
                            "t0_registration_commit": pub_head_sha,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                fake_completed = (
                    json.dumps(
                        {
                            "intent_id": "forged_other_intent_777",
                            "phase": "completed",
                            "completed_at": "2026-12-07T04:58:00+00:00",
                            "candidate_run": "20261207T045800Z_missing_ghost",
                            "candidate_commit": cand_commit_pub,
                            "binary_sha256": "f" * 64,
                            "t0_run": pub_t0.name,
                            "t0_evidence_sha256": t0_ev_al,
                            "t0_registration_commit": pub_head_sha,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                cand_ledger.write_bytes(
                    orig_cledger_b + (fake_started + fake_completed).encode("utf-8")
                )
                return pair

            err_al1 = _io.StringIO()
            try:
                with _ctxlib.redirect_stderr(err_al1), mock.patch.object(
                    PUBLISHER,
                    "render_index_and_history",
                    side_effect=append_missing_completed_run_during_render,
                ):
                    self.assertEqual(PUBLISHER.main([str(pub_cand)], root=pub_repo), 1)
                self.assertFalse(cand_pub_page.exists())
                self.assertIn(
                    "completed entry references missing or non-directory candidate_run '20261207T045800Z_missing_ghost'",
                    err_al1.getvalue(),
                )
            finally:
                cand_ledger.write_bytes(orig_cledger_b)

            bad_other_cand = pub_cand.parent / "20261207T045830Z_bad_gates"
            shutil.copytree(pub_cand, bad_other_cand)
            bad_m_doc = yaml.safe_load(
                (bad_other_cand / "run.yaml").read_text(encoding="utf-8")
            )
            bad_m_doc["timestamp"] = "2026-12-07T04:58:30+00:00"
            (bad_other_cand / "run.yaml").write_text(
                yaml.safe_dump(bad_m_doc, sort_keys=False), encoding="utf-8"
            )
            (bad_other_cand / "gates.json").write_text("{}\n", encoding="utf-8")

            def append_failing_completed_run_during_render(*ra, **rkw):
                pair = orig_render_idx(*ra, **rkw)
                t0_ev_al2 = CHECKER.compute_t0_evidence_sha256(pub_t0)
                bad_bin_sha = str((bad_m_doc.get("binary") or {})["sha256"])
                s2 = (
                    json.dumps(
                        {
                            "intent_id": "forged_other_intent_778",
                            "phase": "started",
                            "recorded_at": "2026-12-07T04:58:00+00:00",
                            "candidate_commit": cand_commit_pub,
                            "t0_run": pub_t0.name,
                            "t0_evidence_sha256": t0_ev_al2,
                            "t0_registration_commit": pub_head_sha,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                c2 = (
                    json.dumps(
                        {
                            "intent_id": "forged_other_intent_778",
                            "phase": "completed",
                            "completed_at": "2026-12-07T04:58:30+00:00",
                            "candidate_run": bad_other_cand.name,
                            "candidate_commit": cand_commit_pub,
                            "binary_sha256": bad_bin_sha,
                            "t0_run": pub_t0.name,
                            "t0_evidence_sha256": t0_ev_al2,
                            "t0_registration_commit": pub_head_sha,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                cand_ledger.write_bytes(orig_cledger_b + (s2 + c2).encode("utf-8"))
                return pair

            err_al2 = _io.StringIO()
            try:
                with _ctxlib.redirect_stderr(err_al2), mock.patch.object(
                    PUBLISHER,
                    "render_index_and_history",
                    side_effect=append_failing_completed_run_during_render,
                ):
                    self.assertEqual(PUBLISHER.main([str(pub_cand)], root=pub_repo), 1)
                self.assertFalse(cand_pub_page.exists())
                self.assertIn(
                    f"concurrently appended completed run {bad_other_cand.name!r} failed T0 gate check",
                    err_al2.getvalue(),
                )
            finally:
                cand_ledger.write_bytes(orig_cledger_b)
                shutil.rmtree(bad_other_cand, ignore_errors=True)

            #     (am) Mutating pub_t0 right after RENAME_EXCHANGE on benchmarks/t0-gates.yaml
            #          inside pin_active_t0.py rolls back t0-gates.yaml and returns 1:
            pub_t0_csv = next(pub_t0.glob("*.csv"))
            saved_pub_t0_csv_b = pub_t0_csv.read_bytes()
            saved_gy_am = gates_p.read_bytes()
            orig_pin_ren2 = PINNER._renameat2_dfd
            pin_ex_count = 0

            def tamper_t0_right_after_gates_exchange(
                s_dfd, src_a, d_dfd, dst_a, fl_a
            ):
                nonlocal pin_ex_count
                orig_pin_ren2(s_dfd, src_a, d_dfd, dst_a, fl_a)
                if fl_a == PINNER._RENAME_EXCHANGE:
                    pin_ex_count += 1
                    if pin_ex_count == 1:
                        pub_t0_csv.write_bytes(saved_pub_t0_csv_b + b"\n")

            try:
                with mock.patch.object(
                    PINNER,
                    "_renameat2_dfd",
                    side_effect=tamper_t0_right_after_gates_exchange,
                ):
                    self.assertEqual(
                        PINNER.main([str(pub_t0), "--gates", str(gates_p)]), 1
                    )
                self.assertEqual(gates_p.read_bytes(), saved_gy_am)
            finally:
                pub_t0_csv.write_bytes(saved_pub_t0_csv_b)

            #     (an) build_for_pencil_rev.sh rejects ambient CARGO_PROFILE_RELEASE_OPT_LEVEL
            #          or RUSTFLAGS overrides, AND check_comparability rejects mismatched
            #          build_codegen_sha256:
            pencil_src_dir = REPO_ROOT / "extern" / "pencil-rs"
            if (pencil_src_dir / ".git").exists():
                for bad_env_k, bad_env_v in (
                    ("CARGO_PROFILE_RELEASE_OPT_LEVEL", "0"),
                    ("RUSTFLAGS", "-C opt-level=1"),
                ):
                    env_override = dict(os.environ)
                    env_override.pop("PBENCH_ALLOW_NONRELEASE", None)
                    env_override[bad_env_k] = bad_env_v
                    bad_build_proc = subprocess.run(
                        [
                            str(REPO_ROOT / "scripts" / "build_for_pencil_rev.sh"),
                            str(pencil_src_dir),
                            str(pathlib.Path(tmp) / "bad-build.env"),
                        ],
                        env=env_override,
                        capture_output=True,
                        text=True,
                    )
                    self.assertNotEqual(bad_build_proc.returncode, 0)
                    self.assertIn(bad_env_k, bad_build_proc.stderr)

            t0_m_cg = yaml.safe_load(
                (pub_t0 / "run.yaml").read_text(encoding="utf-8")
            )
            cand_m_cg = yaml.safe_load(
                (pub_cand / "run.yaml").read_text(encoding="utf-8")
            )
            t0_g_cg = json.loads(
                (pub_t0 / "gates.json").read_text(encoding="utf-8")
            )
            cand_g_cg = json.loads(
                (pub_cand / "gates.json").read_text(encoding="utf-8")
            )
            cand_g_cg["build_codegen_sha256"] = "0" * 64
            cg_errs = CHECKER.check_comparability(
                t0_m_cg,
                cand_m_cg,
                t0_g_cg,
                cand_g_cg,
                T0_SHA,
                72.0,
                repo_root=pub_repo,
            )
            self.assertTrue(
                any("gates.build_codegen_sha256 mismatch" in e for e in cg_errs),
                cg_errs,
            )

            #     (ao) Read-only viewer FDs do NOT block install OR rollback (F_RDLCK lease),
            #          AND if an external writer opens our rejected new inode without writing
            #          before rollback, sbname STILL rolls back to prev_b while preserving the
            #          open writer's inode:
            ro_dir = pathlib.Path(tmp) / "cas-ro-viewer-and-rollback-dir"
            ro_dir.mkdir(parents=True, exist_ok=True)
            ro_dfd = os.open(str(ro_dir), os.O_RDONLY | os.O_DIRECTORY)
            try:
                ro_page = ro_dir / "page.md"
                ro_page.write_bytes(b"ORIG_RO\n")
                pstate_ro = PUBLISHER._read_regular_with_stat_at_dfd(
                    ro_dfd, "page.md"
                )
                assert pstate_ro is not None
                bak_ro = PUBLISHER._stage_temp_bytes_at_dfd(
                    ro_dfd, "page.md", pstate_ro[0], "bak"
                )
                new_ro, new_ro_di = PUBLISHER._stage_temp_bytes_at_dfd(
                    ro_dfd, "page.md", b"NEW_RO\n", "new"
                )
                with ro_page.open("rb") as ro_viewer1:
                    PUBLISHER._atomic_cas_install_at_dfd(
                        ro_dfd,
                        "page.md",
                        new_ro,
                        new_ro_di,
                        b"NEW_RO\n",
                        pstate_ro,
                    )
                    self.assertEqual(ro_viewer1.read(), b"ORIG_RO\n")
                self.assertEqual(ro_page.read_bytes(), b"NEW_RO\n")
                # Open a read-only viewer on the NEW file during rollback -> rollback MUST still succeed!
                with ro_page.open("rb") as ro_viewer2:
                    PUBLISHER._atomic_cas_rollback_at_dfd(
                        ro_dfd,
                        "page.md",
                        new_ro_di,
                        b"NEW_RO\n",
                        pstate_ro,
                        bak_ro,
                    )
                    self.assertEqual(ro_viewer2.read(), b"NEW_RO\n")
                self.assertEqual(ro_page.read_bytes(), b"ORIG_RO\n")
                self.assertEqual(
                    [p.name for p in ro_dir.iterdir() if p.name != "page.md"], []
                )

                # Now open a WRITER on our rejected NEW_RW\n without writing before rollback:
                pstate_rw = PUBLISHER._read_regular_with_stat_at_dfd(
                    ro_dfd, "page.md"
                )
                assert pstate_rw is not None
                bak_rw = PUBLISHER._stage_temp_bytes_at_dfd(
                    ro_dfd, "page.md", pstate_rw[0], "bak"
                )
                new_rw, new_rw_di = PUBLISHER._stage_temp_bytes_at_dfd(
                    ro_dfd, "page.md", b"REJECTED_NEW_RW\n", "new"
                )
                PUBLISHER._atomic_cas_install_at_dfd(
                    ro_dfd,
                    "page.md",
                    new_rw,
                    new_rw_di,
                    b"REJECTED_NEW_RW\n",
                    pstate_rw,
                )
                with ro_page.open("r+b") as rw_holder_on_rejected:
                    held_rej_ino = os.fstat(rw_holder_on_rejected.fileno()).st_ino
                    PUBLISHER._atomic_cas_rollback_at_dfd(
                        ro_dfd,
                        "page.md",
                        new_rw_di,
                        b"REJECTED_NEW_RW\n",
                        pstate_rw,
                        bak_rw,
                    )
                    self.assertEqual(ro_page.read_bytes(), b"ORIG_RO\n")
                    pres_rw = list(ro_dir.glob("page.md.preserved-external.*"))
                    self.assertEqual(len(pres_rw), 1)
                    self.assertEqual(os.lstat(pres_rw[0]).st_ino, held_rej_ino)
            finally:
                os.close(ro_dfd)

            # Also verify pin_active_t0.py rollback succeeds when a read-only viewer opens
            # the newly written t0-gates.yaml right before post-exchange T0 tamper detection!
            ro_gates_holder = []
            pin_ro_ex_count = 0

            def tamper_t0_and_open_ro_viewer_on_gates(
                s_dfd, src_a, d_dfd, dst_a, fl_a
            ):
                nonlocal pin_ro_ex_count
                orig_pin_ren2(s_dfd, src_a, d_dfd, dst_a, fl_a)
                if fl_a == PINNER._RENAME_EXCHANGE:
                    pin_ro_ex_count += 1
                    if pin_ro_ex_count == 1:
                        ro_gates_holder.append(gates_p.open("rb"))
                        pub_t0_csv.write_bytes(saved_pub_t0_csv_b + b"\n")

            try:
                with mock.patch.object(
                    PINNER,
                    "_renameat2_dfd",
                    side_effect=tamper_t0_and_open_ro_viewer_on_gates,
                ):
                    self.assertEqual(
                        PINNER.main([str(pub_t0), "--gates", str(gates_p)]), 1
                    )
                self.assertEqual(gates_p.read_bytes(), saved_gy_am)
            finally:
                for fh in ro_gates_holder:
                    fh.close()
                pub_t0_csv.write_bytes(saved_pub_t0_csv_b)

            #     (ap) External open-for-write during active F_RDLCK + SIGURG lease does NOT
            #          kill our process with SIGIO, and no temporary .* files pollute result/
            #          or benchmarks/ during CAS exchange (aq):
            sig_dir = pathlib.Path(tmp) / "cas-sigurg-lease-dir"
            sig_dir.mkdir(parents=True, exist_ok=True)
            sig_dfd = os.open(str(sig_dir), os.O_RDONLY | os.O_DIRECTORY)
            try:
                sig_file = sig_dir / "slot.tmp"
                sig_file.write_bytes(b"LEASED\n")
                sig_st = os.lstat(sig_file)
                orig_os_unlink_ap = os.unlink

                def writer_probe_before_unlink(p_arg, *ua, **ukw):
                    if p_arg == "slot.tmp":
                        probe_rc = subprocess.call(
                            [
                                sys.executable,
                                "-c",
                                "import errno, os, sys\n"
                                "try:\n"
                                f"    fd = os.open({str(sig_file)!r}, os.O_WRONLY | os.O_NONBLOCK)\n"
                                "    os.close(fd)\n"
                                "    sys.exit(99)\n"
                                "except OSError as e:\n"
                                "    sys.exit(0 if e.errno in (errno.EAGAIN, errno.EWOULDBLOCK) else 98)\n",
                            ]
                        )
                        self.assertEqual(probe_rc, 0)
                    return orig_os_unlink_ap(p_arg, *ua, **ukw)

                with mock.patch("os.unlink", side_effect=writer_probe_before_unlink):
                    self.assertTrue(
                        PUBLISHER._try_leased_match_and_unlink_at_dfd(
                            sig_dfd,
                            "slot.tmp",
                            {
                                (
                                    b"LEASED\n",
                                    (int(sig_st.st_dev), int(sig_st.st_ino)),
                                )
                            },
                        )
                    )
                self.assertFalse(sig_file.exists())
            finally:
                os.close(sig_dfd)

            #     (aq) Zero hidden temporary dentries are created inside result/ during
            #          publish_report.py:
            seen_hidden_in_result: list[str] = []

            def check_no_hidden_in_result(s_dfd, src_a, d_dfd, dst_a, fl_a):
                for dirpath, dirnames, filenames in os.walk(pub_repo / "result"):
                    for nm in [*dirnames, *filenames]:
                        if nm.startswith("."):
                            seen_hidden_in_result.append(nm)
                return orig_ren2(s_dfd, src_a, d_dfd, dst_a, fl_a)

            with mock.patch.object(
                PUBLISHER, "_renameat2_dfd", side_effect=check_no_hidden_in_result
            ):
                self.assertEqual(
                    PUBLISHER.main([str(pub_cand)], root=pub_repo), 0
                )
            self.assertEqual(seen_hidden_in_result, [])

            #     (ar) Mutating pins/pencil-rs.rev or another run's run.yaml AFTER
            #          render_index_and_history (even with all result/**/*.md untouched!) is
            #          caught by _snapshot_index_inputs_nofollow and rolled back:
            pin_rev_p = pub_repo / "pins" / "pencil-rs.rev"
            saved_pin_rev_b = pin_rev_p.read_bytes()
            cand_pub_page.unlink(missing_ok=True)
            saved_idx_ar = (pub_repo / "result" / "INDEX.md").read_bytes()

            def mutate_pin_after_render(*ra, **rkw):
                pair = orig_render_idx(*ra, **rkw)
                pin_rev_p.write_bytes(b"a" * 40 + b"\n")
                return pair

            try:
                with mock.patch.object(
                    PUBLISHER,
                    "render_index_and_history",
                    side_effect=mutate_pin_after_render,
                ):
                    self.assertEqual(
                        PUBLISHER.main([str(pub_cand)], root=pub_repo), 1
                    )
                self.assertFalse(cand_pub_page.exists())
                self.assertEqual(
                    (pub_repo / "result" / "INDEX.md").read_bytes(), saved_idx_ar
                )
            finally:
                pin_rev_p.write_bytes(saved_pin_rev_b)

            #     (as) RUNNER.append_premeasurement_ledger_row serializes on
            #          target/publish_report.lock, AND appending a line to
            #          premeasurement-pairings.jsonl AFTER verify_premeasurement_pairing_witnesses
            #          is caught by the final pre-commit ledger check and rolled back:
            lock_probe_fd = PUBLISHER._acquire_publish_output_lock(
                pub_repo, CHECKER
            )
            try:
                blocked_rc = subprocess.call(
                    [
                        sys.executable,
                        "-c",
                        "import importlib.util, pathlib, signal, sys\n"
                        f"spec = importlib.util.spec_from_file_location('rr', {str(REPO_ROOT / 'scripts' / 'record_run.py')!r})\n"
                        "mod = importlib.util.module_from_spec(spec)\n"
                        "spec.loader.exec_module(mod)\n"
                        "signal.signal(signal.SIGALRM, lambda *_: sys.exit(0))\n"
                        "signal.setitimer(signal.ITIMER_REAL, 0.2)\n"
                        f"mod.append_premeasurement_ledger_row(pathlib.Path({str(cand_ledger)!r}), {{'blocked': True}}, root=pathlib.Path({str(pub_repo)!r}))\n"
                        "sys.exit(99)\n",
                    ]
                )
                self.assertEqual(blocked_rc, 0)
                self.assertEqual(cand_ledger.read_bytes(), orig_cledger_b)
            finally:
                fcntl.flock(lock_probe_fd, fcntl.LOCK_UN)
                os.close(lock_probe_fd)

            pub_checker_as = PUBLISHER.load_gate_checker(pub_repo)
            orig_vppw_as = pub_checker_as.verify_premeasurement_pairing_witnesses
            vppw_calls_as = 0

            def append_ledger_after_vppw(*va, **vkw):
                nonlocal vppw_calls_as
                vppw_calls_as += 1
                orig_vppw_as(*va, **vkw)
                if vppw_calls_as >= 2:
                    late_line = (
                        json.dumps(
                            {
                                "intent_id": "late_after_vppw_888",
                                "phase": "started",
                                "recorded_at": "2026-12-07T04:59:00+00:00",
                                "candidate_commit": cand_commit_pub,
                                "t0_run": pub_t0.name,
                                "t0_evidence_sha256": CHECKER.compute_t0_evidence_sha256(
                                    pub_t0
                                ),
                                "t0_registration_commit": pub_head_sha,
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )
                    cand_ledger.write_bytes(
                        cand_ledger.read_bytes() + late_line.encode("utf-8")
                    )

            err_as = _io.StringIO()
            try:
                with _ctxlib.redirect_stderr(err_as), mock.patch.object(
                    PUBLISHER, "load_gate_checker", return_value=pub_checker_as
                ), mock.patch.object(
                    pub_checker_as,
                    "verify_premeasurement_pairing_witnesses",
                    side_effect=append_ledger_after_vppw,
                ), mock.patch.object(
                    PUBLISHER,
                    "render_index_and_history",
                    side_effect=force_ledger_recheck_and_render,
                ):
                    self.assertEqual(
                        PUBLISHER.main([str(pub_cand)], root=pub_repo), 1
                    )
                self.assertFalse(cand_pub_page.exists())
                self.assertIn(
                    "published output, index inputs, or pairing ledger diverged before commit; rolled back",
                    err_as.getvalue(),
                )
            finally:
                cand_ledger.write_bytes(orig_cledger_b)

            #     (at) build_for_pencil_rev.sh resolves relative OUT_FILE before cd "$PROJECT_DIR"
            #          and rejects Cargo config [profile] overrides in CARGO_HOME:
            if (pencil_src_dir / ".git").exists():
                fake_ch = pathlib.Path(tmp) / "evil-cargo-home"
                fake_ch.mkdir(parents=True, exist_ok=True)
                (fake_ch / "config.toml").write_text(
                    "[profile.release]\nopt-level = 1\n", encoding="utf-8"
                )
                env_ch = dict(os.environ)
                env_ch.pop("PBENCH_ALLOW_NONRELEASE", None)
                env_ch["CARGO_HOME"] = str(fake_ch)
                ch_proc = subprocess.run(
                    [
                        str(REPO_ROOT / "scripts" / "build_for_pencil_rev.sh"),
                        str(pencil_src_dir),
                        "rel-out.env",
                    ],
                    cwd=str(fake_ch),
                    env=env_ch,
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(ch_proc.returncode, 0)
                self.assertIn(
                    "defines codegen/profile/include override(s)",
                    ch_proc.stderr,
                )

            #     (au) Concurrent removal of a separate hardlink during _try_leased_match_and_unlink_at_dfd
            #          does NOT cause a false failure after unlink succeeds:
            hl_dir = pathlib.Path(tmp) / "cas-hardlink-unlink-dir"
            hl_dir.mkdir(parents=True, exist_ok=True)
            hl_dfd = os.open(str(hl_dir), os.O_RDONLY | os.O_DIRECTORY)
            try:
                hl_page = hl_dir / "page.md"
                hl_extra = hl_dir / "extra.link"
                hl_page.write_bytes(b"ORIG_HL\n")
                os.link(hl_page, hl_extra)
                pstate_hl = PUBLISHER._read_regular_with_stat_at_dfd(
                    hl_dfd, "page.md"
                )
                assert pstate_hl is not None
                new_hl, new_hl_di = PUBLISHER._stage_temp_bytes_at_dfd(
                    hl_dfd, "page.md", b"NEW_HL\n", "new"
                )
                orig_unlink_au = os.unlink

                def unlink_with_concurrent_hardlink_drop(p_arg, *ua, **ukw):
                    res_u = orig_unlink_au(p_arg, *ua, **ukw)
                    if p_arg == new_hl and hl_extra.exists():
                        orig_unlink_au(hl_extra)
                    return res_u

                with mock.patch(
                    "os.unlink", side_effect=unlink_with_concurrent_hardlink_drop
                ):
                    PUBLISHER._atomic_cas_install_at_dfd(
                        hl_dfd,
                        "page.md",
                        new_hl,
                        new_hl_di,
                        b"NEW_HL\n",
                        pstate_hl,
                    )
                self.assertEqual(hl_page.read_bytes(), b"NEW_HL\n")
                self.assertFalse(hl_extra.exists())
            finally:
                os.close(hl_dfd)

            #     (av) _snapshot_index_inputs_nofollow records extern/pencil-rs/.git presence +
            #          resolved pin, AND render_index_and_history reads campaign.yaml once before
            #          collect() (no pre-snapshot vs render mismatch):
            snap_in_av, *_ = PUBLISHER._snapshot_index_inputs_nofollow(
                pub_repo, CHECKER
            )
            ext_git_key = pathlib.Path(
                os.path.abspath(
                    str((pub_repo / "extern" / "pencil-rs").resolve() / ".git")
                )
            )
            self.assertIn(ext_git_key, snap_in_av)
            camp_reads_av = 0
            orig_rb_av = CHECKER._read_regular_bytes_nofollow

            def count_camp_reads(p_arg):
                nonlocal camp_reads_av
                if pathlib.Path(p_arg).name == "campaign.yaml":
                    camp_reads_av += 1
                return orig_rb_av(p_arg)

            with mock.patch.object(
                CHECKER, "_read_regular_bytes_nofollow", side_effect=count_camp_reads
            ):
                PUBLISHER.render_index_and_history(pub_repo, CHECKER)
            # Read exactly twice: once in pre_input_blobs (which feeds render!) and once in post_input_blobs!
            self.assertEqual(camp_reads_av, 2)

            #     (aw) Overwriting benchmarks/t0-gates.yaml back to old bytes while pin_active_t0.py
            #          re-verifies t0_dir after RENAME_EXCHANGE causes pin_active_t0.py to return 1:
            saved_gy_aw = gates_p.read_bytes()
            orig_t0_match = PINNER._t0_snapshot_matches_live_disk
            match_calls_aw = 0

            def overwrite_gates_during_second_t0_check(*ma, **mkw):
                nonlocal match_calls_aw
                match_calls_aw += 1
                ok_m = orig_t0_match(*ma, **mkw)
                if match_calls_aw == 2:
                    ext_old = gates_p.parent / ".ext_revert_old_gates"
                    ext_old.write_bytes(saved_gy_aw)
                    os.replace(ext_old, gates_p)
                return ok_m

            try:
                with mock.patch.object(
                    PINNER,
                    "_t0_snapshot_matches_live_disk",
                    side_effect=overwrite_gates_during_second_t0_check,
                ):
                    self.assertEqual(
                        PINNER.main([str(pub_t0), "--gates", str(gates_p)]), 1
                    )
            finally:
                gates_p.write_bytes(saved_gy_aw)

            #     (ax) ENOSPC mid-write in append_premeasurement_ledger_row leaves existing
            #          premeasurement-pairings.jsonl completely intact (zero partial JSON lines
            #          and zero leftover .tmp.* files):
            def fail_write_all_enospc(fd_arg, data_arg):
                os.write(fd_arg, data_arg[:17])
                raise OSError(errno.ENOSPC, "simulated ENOSPC mid-append")

            with mock.patch.object(
                RUNNER, "write_all_fd", side_effect=fail_write_all_enospc
            ):
                with self.assertRaises(OSError) as enospc_exc:
                    RUNNER.append_premeasurement_ledger_row(
                        cand_ledger, {"intent_id": "partial_test"}, root=pub_repo
                    )
                self.assertEqual(enospc_exc.exception.errno, errno.ENOSPC)
            self.assertEqual(cand_ledger.read_bytes(), orig_cledger_b)
            self.assertEqual(
                list(cand_ledger.parent.glob(".premeasurement-pairings.jsonl.tmp.*")),
                [],
            )

            #     (ay) _open_private_cas_dir fails closed with EXDEV instead of creating .cas.*
            #          inside result/ when target/.cas reports a different st_dev:
            res_dfd_ay = os.open(
                str(pub_repo / "result"), os.O_RDONLY | os.O_DIRECTORY
            )
            orig_fstat_ay = os.fstat

            def fake_cross_mount_fstat(fd_arg):
                real_st = orig_fstat_ay(fd_arg)
                if fd_arg == res_dfd_ay:
                    vals = list(real_st)
                    vals[2] = int(real_st.st_dev) + 999999
                    return os.stat_result(vals)
                return real_st

            try:
                with mock.patch("os.fstat", side_effect=fake_cross_mount_fstat):
                    with self.assertRaises(OSError) as exdev_exc:
                        PUBLISHER._open_private_cas_dir(
                            res_dfd_ay, pub_repo, CHECKER
                        )
                    self.assertEqual(exdev_exc.exception.errno, errno.EXDEV)
                self.assertEqual(
                    [
                        p.name
                        for p in (pub_repo / "result").iterdir()
                        if p.name.startswith(".")
                    ],
                    [],
                )
            finally:
                os.close(res_dfd_ay)

            #     (az) build_for_pencil_rev.sh rejects Cargo config `include` and `[env]` codegen overrides:
            if (pencil_src_dir / ".git").exists():
                for bad_cfg_txt in (
                    'include = ["extra.toml"]\n',
                    '[env]\nCARGO_PROFILE_RELEASE_OPT_LEVEL = "1"\n',
                ):
                    inc_ch = pathlib.Path(tmp) / "evil-include-cargo-home"
                    inc_ch.mkdir(parents=True, exist_ok=True)
                    (inc_ch / "config.toml").write_text(bad_cfg_txt, encoding="utf-8")
                    env_inc = dict(os.environ)
                    env_inc.pop("PBENCH_ALLOW_NONRELEASE", None)
                    env_inc["CARGO_HOME"] = str(inc_ch)
                    inc_proc = subprocess.run(
                        [
                            str(REPO_ROOT / "scripts" / "build_for_pencil_rev.sh"),
                            str(pencil_src_dir),
                            "inc-out.env",
                        ],
                        cwd=str(inc_ch),
                        env=env_inc,
                        capture_output=True,
                        text=True,
                    )
                    self.assertNotEqual(inc_proc.returncode, 0)
                    self.assertIn(
                        "defines codegen/profile/include override(s)",
                        inc_proc.stderr,
                    )

            #     (ba) pin_active_t0.py passes snapshotted gates_config_override into checker.evaluate
            #          without re-opening benchmarks/t0-gates.yaml via load_gates_config_dict:
            saved_gy_ba = gates_p.read_bytes()
            try:
                with mock.patch.object(
                    PINNER, "load_checker", return_value=CHECKER
                ), mock.patch.object(
                    CHECKER,
                    "load_gates_config_dict",
                    side_effect=AssertionError(
                        "pin_active_t0.py must not re-open t0-gates.yaml during evaluate()"
                    ),
                ):
                    self.assertEqual(
                        PINNER.main([str(pub_t0), "--gates", str(gates_p)]), 0
                    )
            finally:
                gates_p.write_bytes(saved_gy_ba)

            #     (bb) Interrupting disqualify_recorded_candidate_run right after atomic quarantine
            #          leaves zero half-deleted directory in data/results/, sibling disqualifications
            #          in the same suite NEVER sweep unconfirmed quarantine entries, post-rename inode
            #          verification restores swapped dentries without deleting unverified files, and
            #          re-running disqualify_recorded_candidate_run resumes cleanly:
            resumable_cand = (
                pub_cand.parent / "20261207T045930Z_label__with__max_32chars_valid00"
            )
            resumable_cand_b = pub_cand.parent / "20261207T045935Z_sibling_disq"
            shutil.copytree(pub_cand, resumable_cand)
            shutil.copytree(pub_cand, resumable_cand_b)
            res_m_doc = yaml.safe_load(
                (resumable_cand / "run.yaml").read_text(encoding="utf-8")
            )
            res_m_doc["timestamp"] = "2026-12-07T04:59:30+00:00"
            (resumable_cand / "run.yaml").write_text(
                yaml.safe_dump(res_m_doc, sort_keys=False), encoding="utf-8"
            )
            res_mb_doc = yaml.safe_load(
                (resumable_cand_b / "run.yaml").read_text(encoding="utf-8")
            )
            res_mb_doc["timestamp"] = "2026-12-07T04:59:35+00:00"
            (resumable_cand_b / "run.yaml").write_text(
                yaml.safe_dump(res_mb_doc, sort_keys=False), encoding="utf-8"
            )
            t0_ev_bb = CHECKER.compute_t0_evidence_sha256(pub_t0)
            res_bin_sha = str((res_m_doc.get("binary") or {})["sha256"])
            bb_rows = [
                {
                    "intent_id": "resumable_disq_intent_555",
                    "phase": "started",
                    "recorded_at": "2026-12-07T04:59:10+00:00",
                    "candidate_commit": cand_commit_pub,
                    "t0_run": pub_t0.name,
                    "t0_evidence_sha256": t0_ev_bb,
                    "t0_registration_commit": pub_head_sha,
                },
                {
                    "intent_id": "resumable_disq_intent_555",
                    "phase": "completed",
                    "completed_at": "2026-12-07T04:59:30+00:00",
                    "candidate_run": resumable_cand.name,
                    "candidate_commit": cand_commit_pub,
                    "binary_sha256": res_bin_sha,
                    "t0_run": pub_t0.name,
                    "t0_evidence_sha256": t0_ev_bb,
                    "t0_registration_commit": pub_head_sha,
                },
                {
                    "intent_id": "sibling_disq_intent_556",
                    "phase": "started",
                    "recorded_at": "2026-12-07T04:59:31+00:00",
                    "candidate_commit": cand_commit_pub,
                    "t0_run": pub_t0.name,
                    "t0_evidence_sha256": t0_ev_bb,
                    "t0_registration_commit": pub_head_sha,
                },
                {
                    "intent_id": "sibling_disq_intent_556",
                    "phase": "completed",
                    "completed_at": "2026-12-07T04:59:35+00:00",
                    "candidate_run": resumable_cand_b.name,
                    "candidate_commit": cand_commit_pub,
                    "binary_sha256": res_bin_sha,
                    "t0_run": pub_t0.name,
                    "t0_evidence_sha256": t0_ev_bb,
                    "t0_registration_commit": pub_head_sha,
                },
            ]
            cand_ledger.write_bytes(
                orig_cledger_b
                + "".join(
                    json.dumps(r_bb, sort_keys=True) + "\n" for r_bb in bb_rows
                ).encode("utf-8")
            )
            swap_target_bb = pub_cand.parent / "20261207T045938Z_swap_guard"
            parked_swap_bb = pathlib.Path(tmp) / "parked_swap_guard_bb"
            try:
                with mock.patch.object(
                    RUNNER,
                    "append_premeasurement_ledger_row",
                    side_effect=OSError(
                        errno.ENOSPC, "simulated ledger ENOSPC after quarantine"
                    ),
                ):
                    self.assertEqual(
                        RUNNER.disqualify_recorded_candidate_run(
                            pub_repo, CHECKER, str(resumable_cand), "noisy"
                        ),
                        1,
                    )
                self.assertFalse(resumable_cand.exists())
                q_root_bb = pub_repo / "target" / ".disqualify_quarantine"
                self.assertEqual(len(list(q_root_bb.iterdir())), 1)

                # Disqualifying sibling run B in the SAME suite cleans up B ONLY and
                # preserves run A's unconfirmed quarantine directory!
                self.assertEqual(
                    RUNNER.disqualify_recorded_candidate_run(
                        pub_repo, CHECKER, str(resumable_cand_b), "noisy-b"
                    ),
                    0,
                )
                self.assertFalse(resumable_cand_b.exists())
                remaining_q_bb = [p.name for p in q_root_bb.iterdir()]
                self.assertEqual(len(remaining_q_bb), 1)
                self.assertLess(len(remaining_q_bb[0].encode("utf-8")), 255)
                want_pair_hash_bb = RUNNER._quarantine_pair_digest(
                    resumable_cand.parent.relative_to(pub_repo).as_posix(),
                    resumable_cand.name,
                    "resumable_disq_intent_555",
                )
                self.assertIn(want_pair_hash_bb, remaining_q_bb[0])

                # Post-rename inode guard: swapping leaf right before renameat2 restores the
                # unverified foreign directory and NEVER deletes its contents:
                swap_target_bb.mkdir(parents=True, exist_ok=True)
                st_orig_bb = os.lstat(swap_target_bb)
                orig_di_bb = (int(st_orig_bb.st_dev), int(st_orig_bb.st_ino))
                orig_ren2_bb = RUNNER._renameat2_dfd
                swapped_once_bb = False

                def swap_leaf_before_first_quarantine_rename(
                    s_dfd, s_nm, d_dfd, d_nm, flg
                ):
                    nonlocal swapped_once_bb
                    if not swapped_once_bb and s_nm == swap_target_bb.name:
                        swapped_once_bb = True
                        swap_target_bb.rename(parked_swap_bb)
                        swap_target_bb.mkdir()
                        (swap_target_bb / "foreign_precious.txt").write_text(
                            "DO NOT DELETE\n", encoding="utf-8"
                        )
                    return orig_ren2_bb(s_dfd, s_nm, d_dfd, d_nm, flg)

                with mock.patch.object(
                    RUNNER,
                    "_renameat2_dfd",
                    side_effect=swap_leaf_before_first_quarantine_rename,
                ):
                    q_ok_swap, q_path_swap = RUNNER.quarantine_run_dir_under_root(
                        pub_repo,
                        swap_target_bb,
                        expected_dev_ino=orig_di_bb,
                        intent_id="swap_intent",
                    )
                self.assertFalse(q_ok_swap)
                self.assertIsNone(q_path_swap)
                self.assertTrue((swap_target_bb / "foreign_precious.txt").is_file())

                # Deletion-time inode guard: replacing run A's quarantined directory inside
                # target/.disqualify_quarantine/ with an impostor directory fails closed
                # without deleting the impostor directory!
                q_entry_a = q_root_bb / remaining_q_bb[0]
                q_real_parked = pathlib.Path(tmp) / "parked_real_quarantine_a"
                q_entry_a.rename(q_real_parked)
                q_entry_a.mkdir()
                (q_entry_a / "impostor_quarantine.txt").write_text(
                    "DO NOT DELETE QUARANTINE IMPOSTOR\n", encoding="utf-8"
                )
                self.assertEqual(
                    RUNNER.disqualify_recorded_candidate_run(
                        pub_repo, CHECKER, str(resumable_cand), "noisy"
                    ),
                    1,
                )
                self.assertTrue((q_entry_a / "impostor_quarantine.txt").is_file())
                shutil.rmtree(q_entry_a)
                q_real_parked.rename(q_entry_a)

                # Reversible quarantine deletion across MULTIPLE staged .rb_* mirrors:
                # even when 2 confirmed q4_* entries (including a nested subdirectory) have
                # BOTH been unlinked and cand_ledger is replaced right before the single
                # final verify_still_current() check, BOTH q4_* entries are restored intact
                # from staged_rollbacks and zero .rb_* directories are left behind!
                st_qa = os.lstat(q_entry_a)
                parsed_qa = RUNNER._decode_quarantine_entry_name(q_entry_a.name)
                self.assertIsNotNone(parsed_qa)
                q_extra_tmp = q_root_bb / "tmp_second_q4"
                shutil.copytree(q_entry_a, q_extra_tmp)
                (q_extra_tmp / "nested_sub").mkdir(exist_ok=True)
                (q_extra_tmp / "nested_sub" / "extra.txt").write_text(
                    "nested-quarantine-evidence\n", encoding="utf-8"
                )
                st_qe = os.lstat(q_extra_tmp)
                q_entry_a2 = q_root_bb / (
                    f"q4_{parsed_qa[0]}_{parsed_qa[1]}_{int(st_qe.st_dev)}_{int(st_qe.st_ino)}"
                    f"_{os.getpid()}.secondmirror0002"
                )
                q_extra_tmp.rename(q_entry_a2)
                _ = st_qa
                saved_ledger_mid_bb = cand_ledger.read_bytes()
                orig_rmtree_bb = RUNNER.rmtree_nofollow_under_root
                swapped_ledger_mid_bb = False

                def replace_ledger_after_all_main_rmtrees(
                    rt_arg, td_arg, *, expected_dev_ino=None
                ):
                    nonlocal swapped_ledger_mid_bb
                    ok_rm = orig_rmtree_bb(
                        rt_arg, td_arg, expected_dev_ino=expected_dev_ino
                    )
                    remaining_q4 = [
                        p for p in q_root_bb.iterdir() if p.name.startswith("q4_")
                    ]
                    if (
                        not swapped_ledger_mid_bb
                        and pathlib.Path(td_arg).name.startswith("q4_")
                        and len(remaining_q4) == 0
                    ):
                        # At this exact point BOTH q4_* entries have been removed and BOTH
                        # .rb4_* mirrors are still staged before the final verify_fn()!
                        self.assertEqual(
                            len(
                                [
                                    p
                                    for p in q_root_bb.iterdir()
                                    if p.name.startswith(".rb4_")
                                ]
                            ),
                            2,
                        )
                        swapped_ledger_mid_bb = True
                        tmp_l_bb = cand_ledger.parent / ".mid_rmtree_ledger_swap"
                        tmp_l_bb.write_bytes(orig_cledger_b)
                        os.replace(tmp_l_bb, cand_ledger)
                    return ok_rm

                # First let run A append its disqualified row, while failing at the final check:
                with mock.patch.object(
                    RUNNER,
                    "rmtree_nofollow_under_root",
                    side_effect=replace_ledger_after_all_main_rmtrees,
                ):
                    self.assertEqual(
                        RUNNER.disqualify_recorded_candidate_run(
                            pub_repo, CHECKER, str(resumable_cand), "noisy"
                        ),
                        1,
                    )
                self.assertTrue(swapped_ledger_mid_bb)
                restored_entries_bb = sorted(
                    p for p in q_root_bb.iterdir() if p.name.startswith("q4_")
                )
                self.assertEqual(len(restored_entries_bb), 2)
                self.assertEqual(
                    [p for p in q_root_bb.iterdir() if p.name.startswith(".rb")],
                    [],
                )
                self.assertTrue(
                    all((p / "run.yaml").is_file() for p in restored_entries_bb)
                )
                self.assertTrue(
                    any(
                        (p / "nested_sub" / "extra.txt").is_file()
                        for p in restored_entries_bb
                    )
                )
                _ = saved_ledger_mid_bb

                # Now restore the disqualified ledger, and test that if .rb4_* deletion fails
                # after verify_fn(), disqualify_recorded_candidate_run returns 1 (False from sweep),
                # AND a subsequent scoped --disqualify-run cleans up the leftover .rb4_* mirror!
                cand_ledger.write_bytes(
                    orig_cledger_b
                    + "".join(
                        json.dumps(r_bb, sort_keys=True) + "\n" for r_bb in bb_rows
                    ).encode("utf-8")
                )
                failed_rb_cleanup_bb = False

                def fail_rb4_cleanup_once(
                    rt_arg, td_arg, *, expected_dev_ino=None
                ):
                    nonlocal failed_rb_cleanup_bb
                    if pathlib.Path(td_arg).name.startswith(".rb4_"):
                        failed_rb_cleanup_bb = True
                        return False
                    return orig_rmtree_bb(
                        rt_arg, td_arg, expected_dev_ino=expected_dev_ino
                    )

                with mock.patch.object(
                    RUNNER,
                    "rmtree_nofollow_under_root",
                    side_effect=fail_rb4_cleanup_once,
                ):
                    self.assertEqual(
                        RUNNER.disqualify_recorded_candidate_run(
                            pub_repo, CHECKER, str(resumable_cand), "noisy"
                        ),
                        1,
                    )
                self.assertTrue(failed_rb_cleanup_bb)
                self.assertEqual(
                    len([p for p in q_root_bb.iterdir() if p.name.startswith(".rb4_")]),
                    2,
                )
                # Scoped retry cleans up the leftover .rb4_* mirrors cleanly (exit 0),
                # and a subsequent duplicate call once quarantine is empty returns 1!
                self.assertEqual(
                    RUNNER.disqualify_recorded_candidate_run(
                        pub_repo, CHECKER, str(resumable_cand), "noisy"
                    ),
                    0,
                )
                self.assertEqual(list(q_root_bb.iterdir()), [])
                self.assertEqual(
                    RUNNER.disqualify_recorded_candidate_run(
                        pub_repo, CHECKER, str(resumable_cand), "noisy"
                    ),
                    1,
                )
                self.assertIn(
                    '"phase": "disqualified"',
                    cand_ledger.read_text(encoding="utf-8"),
                )
            finally:
                cand_ledger.write_bytes(orig_cledger_b)
                shutil.rmtree(resumable_cand, ignore_errors=True)
                shutil.rmtree(resumable_cand_b, ignore_errors=True)
                shutil.rmtree(swap_target_bb, ignore_errors=True)
                shutil.rmtree(parked_swap_bb, ignore_errors=True)
                RUNNER.sweep_disqualify_quarantine_under_root(pub_repo)

            #     (bc) Uncoordinated concurrent overwrite of premeasurement-pairings.jsonl BOTH
            #          before AND after RENAME_EXCHANGE fails closed with AmbiguousLedgerAppendError
            #          (preserving run_dir!) without losing external content, missing tmp_name returns
            #          False in _try_leased_match_and_unlink_at_dfd, AND directory fsync errors propagate:
            missing_dfd_bc = os.open(
                str(cand_ledger.parent), os.O_RDONLY | os.O_DIRECTORY
            )
            try:
                self.assertFalse(
                    RUNNER._try_leased_match_and_unlink_at_dfd(
                        missing_dfd_bc, ".definitely_missing_cas_tmp", set()
                    )
                )
            finally:
                os.close(missing_dfd_bc)

            orig_rr_write = RUNNER.write_all_fd

            def external_ledger_edit_during_stage(fd_arg, data_arg):
                orig_rr_write(fd_arg, data_arg)
                ext_l = cand_ledger.parent / ".ext_ledger_swap"
                ext_l.write_bytes(orig_cledger_b + b'{"external_concurrent":true}\n')
                os.replace(ext_l, cand_ledger)

            try:
                with mock.patch.object(
                    RUNNER, "write_all_fd", side_effect=external_ledger_edit_during_stage
                ):
                    with self.assertRaises(
                        RUNNER.AmbiguousLedgerAppendError
                    ) as cas_l_exc:
                        RUNNER.append_premeasurement_ledger_row(
                            cand_ledger, {"our_append": True}, root=pub_repo
                        )
                    self.assertEqual(cas_l_exc.exception.errno, errno.EAGAIN)
                self.assertEqual(
                    cand_ledger.read_bytes(),
                    orig_cledger_b + b'{"external_concurrent":true}\n',
                )
            finally:
                cand_ledger.write_bytes(orig_cledger_b)

            orig_try_leased_bc = RUNNER._try_leased_match_and_unlink_at_dfd

            def external_ledger_overwrite_post_exchange(*t_args, **t_kwargs):
                res_tl = orig_try_leased_bc(*t_args, **t_kwargs)
                if res_tl:
                    ext_post = cand_ledger.parent / ".ext_ledger_post_exchange"
                    ext_post.write_bytes(
                        orig_cledger_b + b'{"external_post_exchange":true}\n'
                    )
                    os.replace(ext_post, cand_ledger)
                return res_tl

            try:
                with mock.patch.object(
                    RUNNER,
                    "_try_leased_match_and_unlink_at_dfd",
                    side_effect=external_ledger_overwrite_post_exchange,
                ):
                    with self.assertRaises(
                        RUNNER.AmbiguousLedgerAppendError
                    ) as post_ex_exc:
                        RUNNER.append_premeasurement_ledger_row(
                            cand_ledger, {"lost_append": True}, root=pub_repo
                        )
                    self.assertEqual(post_ex_exc.exception.errno, errno.EAGAIN)
                self.assertEqual(
                    cand_ledger.read_bytes(),
                    orig_cledger_b + b'{"external_post_exchange":true}\n',
                )
            finally:
                cand_ledger.write_bytes(orig_cledger_b)

            orig_fsync_bc = os.fsync

            def fail_dir_fsync_on_second(fd_arg):
                if (
                    RUNNER.stat.S_ISDIR(os.fstat(fd_arg).st_mode)
                    and cand_ledger.is_file()
                    and b'"fsync_test": true' in cand_ledger.read_bytes()
                ):
                    raise OSError(errno.EIO, "simulated directory fsync EIO")
                return orig_fsync_bc(fd_arg)

            try:
                with mock.patch("os.fsync", side_effect=fail_dir_fsync_on_second):
                    with self.assertRaises(RUNNER.AmbiguousLedgerAppendError) as fsync_exc:
                        RUNNER.append_premeasurement_ledger_row(
                            cand_ledger, {"fsync_test": True}, root=pub_repo
                        )
                    self.assertEqual(fsync_exc.exception.errno, errno.EIO)
            finally:
                cand_ledger.write_bytes(orig_cledger_b)

            # Opening a writable FD on cand_ledger right after directory fsync (when the row
            # IS already installed!) raises AmbiguousLedgerAppendError so callers preserve run_dir:
            held_wfd_bc: list[int] = []

            def open_writer_after_dir_fsync(fd_arg):
                ret_fs = orig_fsync_bc(fd_arg)
                if len(held_wfd_bc) == 0 and cand_ledger.is_file():
                    if b'"ambiguous_open_writer": true' in cand_ledger.read_bytes():
                        held_wfd_bc.append(os.open(str(cand_ledger), os.O_WRONLY))
                return ret_fs

            try:
                with mock.patch("os.fsync", side_effect=open_writer_after_dir_fsync):
                    with self.assertRaises(RUNNER.AmbiguousLedgerAppendError):
                        RUNNER.append_premeasurement_ledger_row(
                            cand_ledger,
                            {"ambiguous_open_writer": True},
                            root=pub_repo,
                        )
            finally:
                for wfd_close in held_wfd_bc:
                    os.close(wfd_close)
                cand_ledger.write_bytes(orig_cledger_b)

            # Even a plain os.read EIO during post-install verification (PLUS an os.close EIO
            # in finally!) still raises AmbiguousLedgerAppendError without being overwritten:
            orig_os_read_bc = os.read
            orig_os_close_bc = os.close

            def fail_post_install_read(fd_arg, n_arg):
                if cand_ledger.is_file():
                    with open(cand_ledger, "rb") as _raw_f_bc:
                        cur_cl_b = _raw_f_bc.read()
                    if b'"ambiguous_read_eio": true' in cur_cl_b:
                        st_r = os.fstat(fd_arg)
                        st_cl = os.lstat(cand_ledger)
                        if (
                            int(st_r.st_dev) == int(st_cl.st_dev)
                            and int(st_r.st_ino) == int(st_cl.st_ino)
                        ):
                            raise OSError(
                                errno.EIO, "simulated post-install os.read EIO"
                            )
                return orig_os_read_bc(fd_arg, n_arg)

            close_fail_triggered_bc = False

            def fail_one_close_after_install(fd_arg):
                nonlocal close_fail_triggered_bc
                orig_os_close_bc(fd_arg)
                if (
                    not close_fail_triggered_bc
                    and cand_ledger.is_file()
                    and b'"ambiguous_read_eio": true' in cand_ledger.read_bytes()
                ):
                    close_fail_triggered_bc = True
                    raise OSError(errno.EIO, "simulated finally os.close EIO")

            try:
                with (
                    mock.patch("os.read", side_effect=fail_post_install_read),
                    mock.patch("os.close", side_effect=fail_one_close_after_install),
                ):
                    with self.assertRaises(RUNNER.AmbiguousLedgerAppendError):
                        RUNNER.append_premeasurement_ledger_row(
                            cand_ledger,
                            {"ambiguous_read_eio": True},
                            root=pub_repo,
                        )
            finally:
                cand_ledger.write_bytes(orig_cledger_b)

            # Even a KeyboardInterrupt after the new ledger row is installed is wrapped into
            # AmbiguousLedgerAppendError so callers preserve run_dir!
            def kbint_post_install_read(fd_arg, n_arg):
                if cand_ledger.is_file():
                    with open(cand_ledger, "rb") as _raw_f_kb:
                        cur_kb_b = _raw_f_kb.read()
                    if b'"ambiguous_kbint": true' in cur_kb_b:
                        st_r = os.fstat(fd_arg)
                        st_cl = os.lstat(cand_ledger)
                        if (
                            int(st_r.st_dev) == int(st_cl.st_dev)
                            and int(st_r.st_ino) == int(st_cl.st_ino)
                        ):
                            raise KeyboardInterrupt("simulated Ctrl-C after ledger install")
                return orig_os_read_bc(fd_arg, n_arg)

            try:
                with mock.patch("os.read", side_effect=kbint_post_install_read):
                    with self.assertRaises(RUNNER.AmbiguousLedgerAppendError):
                        RUNNER.append_premeasurement_ledger_row(
                            cand_ledger,
                            {"ambiguous_kbint": True},
                            root=pub_repo,
                        )
            finally:
                cand_ledger.write_bytes(orig_cledger_b)

            # KeyboardInterrupt BOTH immediately after _renameat2_dfd returns AND during outer
            # finally os.rmdir cleanup STILL raises AmbiguousLedgerAppendError (never leaking
            # raw KeyboardInterrupt or unlinking the exchanged previous ledger file!):
            orig_ren2_bc = RUNNER._renameat2_dfd

            def kbint_right_after_exchange(*r_args):
                orig_ren2_bc(*r_args)
                raise KeyboardInterrupt("simulated Ctrl-C right after kernel renameat2")

            try:
                with mock.patch.object(
                    RUNNER, "_renameat2_dfd", side_effect=kbint_right_after_exchange
                ):
                    with self.assertRaises(RUNNER.AmbiguousLedgerAppendError):
                        RUNNER.append_premeasurement_ledger_row(
                            cand_ledger,
                            {"ambiguous_kbint_post_ren": True},
                            root=pub_repo,
                        )
                cas_left_files = list((pub_repo / "target" / ".cas").rglob("ledger.new"))
                self.assertEqual(len(cas_left_files), 1)
                self.assertEqual(cas_left_files[0].read_bytes(), orig_cledger_b)
            finally:
                shutil.rmtree(pub_repo / "target" / ".cas", ignore_errors=True)
                cand_ledger.write_bytes(orig_cledger_b)

            orig_os_rmdir_bc = os.rmdir

            def kbint_in_outer_rmdir(p_arg, *rm_args, **rm_kwargs):
                orig_os_rmdir_bc(p_arg, *rm_args, **rm_kwargs)
                if str(p_arg).startswith("txn."):
                    raise KeyboardInterrupt("simulated Ctrl-C during outer CAS rmdir")

            fds_before_rm_kb = set(os.listdir("/proc/self/fd"))
            try:
                with mock.patch("os.rmdir", side_effect=kbint_in_outer_rmdir):
                    with self.assertRaises(RUNNER.AmbiguousLedgerAppendError):
                        RUNNER.append_premeasurement_ledger_row(
                            cand_ledger,
                            {"ambiguous_kbint_outer_cleanup": True},
                            root=pub_repo,
                        )
                self.assertEqual(set(os.listdir("/proc/self/fd")), fds_before_rm_kb)
            finally:
                cand_ledger.write_bytes(orig_cledger_b)

            #     (bd) Transiently moving a sibling published .md page away OR transiently
            #          swapping mf.parent to a symlink during source.resolve() != mf.parent.resolve()
            #          inside gen_index.collect() fails closed and rolls back, AND safe_resolve_pin
            #          refuses un-snapshotted pin keys:
            self.assertEqual(PUBLISHER.main([str(pub_cand)], root=pub_repo), 0)
            saved_idx_bd = (pub_repo / "result" / "INDEX.md").read_bytes()
            saved_hist_bd = (pub_repo / "result" / "HISTORY.md").read_bytes()
            orig_collect_bd = PUBLISHER.toolkit_gen_index.collect
            parked_sib_bd = pathlib.Path(tmp) / "parked_sibling_page_during_collect.md"

            def hide_sibling_only_during_collect():
                sibling_t0_page.rename(parked_sib_bd)
                try:
                    return orig_collect_bd()
                finally:
                    parked_sib_bd.rename(sibling_t0_page)

            with mock.patch.object(
                PUBLISHER.toolkit_gen_index,
                "collect",
                side_effect=hide_sibling_only_during_collect,
            ):
                self.assertEqual(
                    gen_idx_mod.main(["--write"], root=pub_repo), 1
                )
            self.assertEqual(
                (pub_repo / "result" / "INDEX.md").read_bytes(), saved_idx_bd
            )
            self.assertEqual(
                (pub_repo / "result" / "HISTORY.md").read_bytes(), saved_hist_bd
            )

            # KeyboardInterrupt immediately after kernel _renameat2_dfd exchanges HISTORY.md
            # (BEFORE _try_leased_match_and_unlink_at_dfd even runs!) rolls back HISTORY.md,
            # INDEX.md, AND the published page cleanly with zero leftover target/.cas/txn.* dirs!
            saved_cand_page_bd = cand_pub_page.read_bytes()
            custom_prev_hist_bd = saved_hist_bd + b"\n<!-- prior-history-marker -->\n"
            (pub_repo / "result" / "HISTORY.md").write_bytes(custom_prev_hist_bd)
            orig_pub_ren2_bd = PUBLISHER._renameat2_dfd
            fired_hist_ren2_bd = False

            def kbint_right_after_history_renameat2(
                s_dfd, s_nm, d_dfd, d_nm, flg
            ):
                nonlocal fired_hist_ren2_bd
                orig_pub_ren2_bd(s_dfd, s_nm, d_dfd, d_nm, flg)
                if not fired_hist_ren2_bd and d_nm == "HISTORY.md":
                    fired_hist_ren2_bd = True
                    raise KeyboardInterrupt(
                        "simulated Ctrl-C immediately upon HISTORY.md renameat2"
                    )

            try:
                with mock.patch.object(
                    PUBLISHER,
                    "_renameat2_dfd",
                    side_effect=kbint_right_after_history_renameat2,
                ):
                    with self.assertRaises(KeyboardInterrupt):
                        PUBLISHER.main([str(pub_cand)], root=pub_repo)
                self.assertTrue(fired_hist_ren2_bd)
                self.assertEqual(
                    (pub_repo / "result" / "HISTORY.md").read_bytes(),
                    custom_prev_hist_bd,
                )
                self.assertEqual(
                    (pub_repo / "result" / "INDEX.md").read_bytes(), saved_idx_bd
                )
                self.assertEqual(cand_pub_page.read_bytes(), saved_cand_page_bd)
                self.assertEqual(
                    list((pub_repo / "target" / ".cas").glob("txn.*")), []
                )
                self.assertEqual(
                    list((pub_repo / "result").glob(".cas*")), []
                )
            finally:
                (pub_repo / "result" / "HISTORY.md").write_bytes(saved_hist_bd)

            # Transient symlink swap of pub_t0 ONLY during page_source()/resolve() inside collect():
            parked_t0_bd = pathlib.Path(tmp) / "parked_pub_t0_during_resolve"
            dummy_elsewhere_bd = pathlib.Path(tmp) / "elsewhere_t0_target"
            dummy_elsewhere_bd.mkdir(parents=True, exist_ok=True)

            def swap_t0_during_collect_resolve():
                orig_ps_inner = PUBLISHER.toolkit_gen_index.page_source

                def ps_with_transient_symlink(pg_arg):
                    src_ret = orig_ps_inner(pg_arg)
                    if (
                        src_ret is not None
                        and pathlib.Path(os.path.abspath(str(src_ret)))
                        == pathlib.Path(os.path.abspath(str(pub_t0)))
                        and not os.path.islink(pub_t0)
                    ):
                        pub_t0.rename(parked_t0_bd)
                        os.symlink(dummy_elsewhere_bd, pub_t0)
                    return src_ret

                PUBLISHER.toolkit_gen_index.page_source = ps_with_transient_symlink
                try:
                    return orig_collect_bd()
                finally:
                    PUBLISHER.toolkit_gen_index.page_source = orig_ps_inner
                    if os.path.islink(pub_t0):
                        pub_t0.unlink()
                        parked_t0_bd.rename(pub_t0)

            with mock.patch.object(
                PUBLISHER.toolkit_gen_index,
                "collect",
                side_effect=swap_t0_during_collect_resolve,
            ):
                self.assertEqual(
                    gen_idx_mod.main(["--write"], root=pub_repo), 1
                )
            self.assertEqual(
                (pub_repo / "result" / "INDEX.md").read_bytes(), saved_idx_bd
            )
            self.assertEqual(
                (pub_repo / "result" / "HISTORY.md").read_bytes(), saved_hist_bd
            )

            snap_in_bd, _, _, snap_dom_bd, snap_eg_bd, snap_rp_bd = (
                PUBLISHER._snapshot_index_inputs_nofollow(pub_repo, CHECKER)
            )
            with PUBLISHER._nofollow_toolkit_io_guard(
                pub_repo,
                CHECKER,
                preloaded_file_bytes=snap_in_bd,
                snapshot_domains=snap_dom_bd,
                snapshot_extern_gits=snap_eg_bd,
                snapshot_resolved_pins=snap_rp_bd,
            ):
                with self.assertRaises(ValueError):
                    PUBLISHER.toolkit_gen_index.resolve_pin(
                        "untracked-tag-outside-snapshot",
                        pub_repo / "extern" / "pencil-rs",
                    )

            # Transient checkout HEAD mutation of extern/pencil-rs ONLY during gen_index.collect()
            # (and restored before post_input_blobs) fails closed via safe_invalidating_distance:
            ext_co_bd = pub_repo / "extern" / "pencil-rs"
            orig_ext_head_bd = subprocess.check_output(
                ["git", "-C", str(ext_co_bd), "rev-parse", "HEAD"], text=True
            ).strip()

            def mutate_extern_checkout_during_collect():
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(ext_co_bd),
                        "commit",
                        "--allow-empty",
                        "-q",
                        "-m",
                        "transient-during-collect",
                    ],
                    check=True,
                )
                try:
                    return orig_collect_bd()
                finally:
                    subprocess.run(
                        [
                            "git",
                            "-C",
                            str(ext_co_bd),
                            "reset",
                            "--hard",
                            "-q",
                            orig_ext_head_bd,
                        ],
                        check=True,
                    )

            with mock.patch.object(
                PUBLISHER.toolkit_gen_index,
                "collect",
                side_effect=mutate_extern_checkout_during_collect,
            ):
                self.assertEqual(gen_idx_mod.main(["--write"], root=pub_repo), 1)
            self.assertEqual(
                (pub_repo / "result" / "INDEX.md").read_bytes(), saved_idx_bd
            )
            self.assertEqual(
                (pub_repo / "result" / "HISTORY.md").read_bytes(), saved_hist_bd
            )

            #     (be) Mutating binary-info.txt INSIDE commit_new_files_transaction AFTER sidecars
            #          are linked and right BEFORE gates.json is linked aborts gate commit and rolls
            #          back all sidecars + .record_gates.txn:
            rg_cand_be = pub_cand.parent / "20261207T045945Z_rg_tamper"
            shutil.copytree(pub_cand, rg_cand_be)
            for imm_rm in (
                "gates.json",
                "pbench-launch",
                "Cargo.lock.resolved",
                "suite.yaml",
            ):
                (rg_cand_be / imm_rm).unlink(missing_ok=True)
            for gg_rm in rg_cand_be.glob("gates-*.guard"):
                gg_rm.unlink()
            orig_binfo_be = (rg_cand_be / "binary-info.txt").read_bytes()
            cand_gates_be = json.loads(
                (pub_cand / "gates.json").read_text(encoding="utf-8")
            )
            cand_manifest_be = yaml.safe_load(
                (rg_cand_be / "run.yaml").read_text(encoding="utf-8")
            )
            cand_cpupol_be = json.loads(
                (rg_cand_be / "cpu-policies.json").read_text(encoding="utf-8")
            )
            be_started = (
                json.dumps(
                    {
                        "intent_id": "rg_tamper_intent_777",
                        "phase": "started",
                        "recorded_at": "2026-12-07T04:54:50+00:00",
                        "candidate_commit": cand_commit_pub,
                        "t0_run": pub_t0.name,
                        "t0_evidence_sha256": t0_ev_bb,
                        "t0_registration_commit": pub_head_sha,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            be_completed = (
                json.dumps(
                    {
                        "intent_id": "rg_tamper_intent_777",
                        "phase": "completed",
                        "completed_at": "2026-12-07T04:55:00Z",
                        "candidate_run": rg_cand_be.name,
                        "candidate_commit": cand_commit_pub,
                        "binary_sha256": cand_gates_be["binary_sha256"],
                        "t0_run": pub_t0.name,
                        "t0_evidence_sha256": t0_ev_bb,
                        "t0_registration_commit": pub_head_sha,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            cand_ledger.write_bytes(
                orig_cledger_b + (be_started + be_completed).encode("utf-8")
            )
            orig_link_staged_be = RECORDER._link_staged_temp_file

            def tamper_after_gates_linked(
                tmp_p_arg, dest_arg, exp_di_arg, **l_kw
            ):
                orig_link_staged_be(tmp_p_arg, dest_arg, exp_di_arg, **l_kw)
                if pathlib.Path(dest_arg).name == "gates.json":
                    # Leases ARE already held AND gates.json has JUST been linked!
                    # Replace binary-info.txt dentry via atomic os.replace right before
                    # post-fsync dentry verification and COMMITTED WAL footer:
                    rep_binfo = rg_cand_be / ".binfo_swap_tmp"
                    rep_binfo.write_bytes(orig_binfo_be + b"swapped_after_gates_link=1\n")
                    os.replace(rep_binfo, rg_cand_be / "binary-info.txt")

            pinned_dfd_be = os.open(
                str(rg_cand_be), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            )
            try:
                with (
                    mock.patch.object(
                        RECORDER,
                        "collect_live_host_state",
                        return_value=dict(cand_manifest_be["host"]),
                    ),
                    mock.patch.object(
                        RECORDER,
                        "collect_measured_cpu_policies",
                        return_value=dict(cand_cpupol_be),
                    ),
                    mock.patch.object(
                        RECORDER,
                        "verify_clean_matching_measurement_harness",
                        return_value=None,
                    ),
                    mock.patch.object(
                        RECORDER,
                        "_link_staged_temp_file",
                        side_effect=tamper_after_gates_linked,
                    ),
                    self.assertRaises(SystemExit) as rg_be_exc,
                ):
                    RECORDER._run_record_gates_with_snapshot(
                        args=argparse.Namespace(
                            suite_id="pencil-local",
                            run_dir=str(rg_cand_be),
                            out=None,
                            unpinned=True,
                            allow_dirty=False,
                            allow_nonrelease=False,
                        ),
                        out_path=rg_cand_be / "gates.json",
                        root=pub_repo,
                        suite={"runs": []},
                        suite_sha256=cand_manifest_be["suite_sha256"],
                        suite_raw_bytes=(
                            pub_repo / "benchmarks" / "suites" / "pencil-local.yaml"
                        ).read_bytes(),
                        staged_launch=pub_cand / "pbench-launch",
                        binary_bytes=(pub_cand / "pbench-launch").read_bytes(),
                        lock_bytes=(pub_cand / "Cargo.lock.resolved").read_bytes(),
                        binary_sha256=cand_gates_be["binary_sha256"],
                        pbench_elf_sha256=cand_gates_be["pbench_elf_sha256"],
                        resolved_lock_sha256=cand_gates_be["resolved_lock_sha256"],
                        ident={
                            k: cand_gates_be[k]
                            for k in (
                                "library_commit",
                                "library_dirty",
                                "build_profile",
                                "build_rustc",
                                "build_codegen_sha256",
                                "mpi_library_version",
                                "mpi_library_sha256",
                                "fftw_available",
                                "fftw_f64_version",
                                "fftw_f64_sha256",
                                "fftw_f32_version",
                                "fftw_f32_sha256",
                                "t0_baseline_run",
                                "t0_baseline_evidence_sha256",
                                "t0_registration_commit",
                            )
                            if k in cand_gates_be
                        },
                        pinned_dir_fd=pinned_dfd_be,
                        preloaded_checker=CHECKER,
                    )
                self.assertIn(
                    "binary-info.txt changed concurrently during gate collection",
                    str(rg_be_exc.exception),
                )
                for rolled_back_name in (
                    "gates.json",
                    "pbench-launch",
                    "Cargo.lock.resolved",
                    "suite.yaml",
                    ".record_gates.txn",
                ):
                    self.assertFalse(
                        (rg_cand_be / rolled_back_name).exists(), rolled_back_name
                    )

                # v3 WAL without COMMITTED footer (or with truncated "COMMI" footer!) is
                # REJECTED by publish_report.py / pin_active_t0.py / check_t0_gates.py AND
                # rolled back by recover_uncommitted_gate_txn!
                uncomm_wal_pub = pub_cand / ".record_gates.txn"
                st_pc_gj = os.lstat(pub_cand / "gates.json")
                uncomm_wal_pub.write_text(
                    "#record_gates_txn_v3\n"
                    f"{int(st_pc_gj.st_dev)} {int(st_pc_gj.st_ino)} .tmp.gates.json.u1 gates.json\n",
                    encoding="utf-8",
                )
                try:
                    self.assertEqual(PUBLISHER.main([str(pub_cand)], root=pub_repo), 1)
                finally:
                    uncomm_wal_pub.unlink(missing_ok=True)

                # Even if COMMITTED\n was written to .record_gates.txn, while the writer still
                # holds txn_fd open O_WRONLY (before post-fsync check / close!), standalone
                # check_t0_gates.py rejects via F_SETLEASE(F_RDLCK)!
                inprog_fd = os.open(
                    str(uncomm_wal_pub),
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o600,
                )
                try:
                    os.write(
                        inprog_fd,
                        (
                            "#record_gates_txn_v3\n"
                            f"{int(st_pc_gj.st_dev)} {int(st_pc_gj.st_ino)} .tmp.gates.json.u1 gates.json\n"
                            "COMMITTED\n"
                        ).encode("utf-8"),
                    )
                    with self.assertRaises(ValueError) as inprog_exc:
                        CHECKER._verify_no_uncommitted_gate_wal("cand", pub_cand)
                    self.assertIn("gate transaction in progress", str(inprog_exc.exception))
                finally:
                    os.close(inprog_fd)
                    uncomm_wal_pub.unlink(missing_ok=True)

                # Malformed temp-name, missing first-line WAL header, mid-WAL blank/comment line,
                # trailing blank line after COMMITTED\n, CR (\r) separator, and trailing space on
                # an ownership line are all rejected identically by BOTH
                # _verify_no_uncommitted_gate_wal and recover_uncommitted_gate_txn!
                for bad_wal_txt in (
                    "#record_gates_txn_v3\n"
                    f"{int(st_pc_gj.st_dev)} {int(st_pc_gj.st_ino)} BAD_TMP_NAME gates.json\n"
                    "COMMITTED\n",
                    f"{int(st_pc_gj.st_dev)} {int(st_pc_gj.st_ino)} .tmp.gates.json.u1 gates.json\n",
                    "#record_gates_txn_v3\n\n"
                    f"{int(st_pc_gj.st_dev)} {int(st_pc_gj.st_ino)} .tmp.gates.json.u1 gates.json\n"
                    "COMMITTED\n",
                    "#record_gates_txn_v3\n"
                    f"{int(st_pc_gj.st_dev)} {int(st_pc_gj.st_ino)} .tmp.gates.json.u1 gates.json\n"
                    "COMMITTED\n\n",
                    "#record_gates_txn_v3\r\n"
                    f"{int(st_pc_gj.st_dev)} {int(st_pc_gj.st_ino)} .tmp.gates.json.u1 gates.json\r\n"
                    "COMMITTED\r\n",
                    "#record_gates_txn_v3\n"
                    f"{int(st_pc_gj.st_dev)} {int(st_pc_gj.st_ino)} .tmp.gates.json.u1 gates.json \n"
                    "COMMITTED\n",
                ):
                    uncomm_wal_pub.write_bytes(bad_wal_txt.encode("utf-8"))
                    try:
                        with self.assertRaises(ValueError):
                            CHECKER._verify_no_uncommitted_gate_wal("cand", pub_cand)
                        with self.assertRaises(SystemExit):
                            RECORDER.recover_uncommitted_gate_txn(pub_cand)
                    finally:
                        uncomm_wal_pub.unlink(missing_ok=True)

                for empty_or_partial_hdr in ("", "#record_gates_txn"):
                    (rg_cand_be / ".record_gates.txn").write_text(
                        empty_or_partial_hdr, encoding="utf-8"
                    )
                    RECORDER.recover_uncommitted_gate_txn(
                        rg_cand_be, dir_fd=pinned_dfd_be
                    )
                    self.assertFalse((rg_cand_be / ".record_gates.txn").exists())

                # Legacy v2 WAL missing trailing LF on its final ownership line is treated
                # identically as uncommitted by BOTH _verify_no_uncommitted_gate_wal and recovery!
                (rg_cand_be / "pbench-launch").write_bytes(b"v2-trunc-launch")
                (rg_cand_be / "gates.json").write_bytes(b"{}")
                st_v2_pb = os.lstat(rg_cand_be / "pbench-launch")
                st_v2_gj = os.lstat(rg_cand_be / "gates.json")
                (rg_cand_be / ".record_gates.txn").write_text(
                    "#record_gates_txn_v2\n"
                    f"{int(st_v2_pb.st_dev)} {int(st_v2_pb.st_ino)} .tmp.pbench-launch.v2a pbench-launch\n"
                    f"{int(st_v2_gj.st_dev)} {int(st_v2_gj.st_ino)} .tmp.gates.json.v2b gates.json",
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError) as v2_tr_exc:
                    CHECKER._verify_no_uncommitted_gate_wal("cand", rg_cand_be)
                self.assertIn("uncommitted gate transaction WAL", str(v2_tr_exc.exception))
                RECORDER.recover_uncommitted_gate_txn(rg_cand_be, dir_fd=pinned_dfd_be)
                self.assertFalse((rg_cand_be / "pbench-launch").exists())
                (rg_cand_be / "gates.json").unlink(missing_ok=True)
                self.assertFalse((rg_cand_be / ".record_gates.txn").exists())

                # Committed v3 WAL (with COMMITTED\n) NEVER rolls back remaining committed
                # outputs if one output artifact was subsequently removed or replaced!
                (rg_cand_be / "pbench-launch").write_bytes(b"committed-launch")
                (rg_cand_be / "gates.json").write_bytes(b'{"committed":true}\n')
                st_cm_pb = os.lstat(rg_cand_be / "pbench-launch")
                st_cm_gj = os.lstat(rg_cand_be / "gates.json")
                (rg_cand_be / ".record_gates.txn").write_text(
                    "#record_gates_txn_v3\n"
                    f"{int(st_cm_pb.st_dev)} {int(st_cm_pb.st_ino)} .tmp.pbench-launch.c1 pbench-launch\n"
                    f"{int(st_cm_gj.st_dev)} {int(st_cm_gj.st_ino)} .tmp.gates.json.c2 gates.json\n"
                    "COMMITTED\n",
                    encoding="utf-8",
                )
                (rg_cand_be / "gates.json").unlink()
                with self.assertRaises(SystemExit) as cm_mis_exc:
                    RECORDER.recover_uncommitted_gate_txn(
                        rg_cand_be, dir_fd=pinned_dfd_be
                    )
                self.assertIn(
                    "refusing to delete committed evidence",
                    str(cm_mis_exc.exception),
                )
                self.assertTrue((rg_cand_be / "pbench-launch").is_file())
                (rg_cand_be / "pbench-launch").unlink()
                (rg_cand_be / ".record_gates.txn").unlink()

                # Every possible partial prefix (1..len) of a gates-<regime>-<threads>t.guard
                # WAL ownership line is parsed identically as uncommitted (has_truncated_tail=True,
                # NEVER malformed!) by BOTH check_t0_gates.py and record_gates.py, and recovered!
                full_guard_rec_be = (
                    "12 34 .tmp.gates-local-1d-1t.guard.g9 gates-local-1d-1t.guard"
                )
                for k_pref in range(1, len(full_guard_rec_be) + 1):
                    part_ln = full_guard_rec_be[:k_pref]
                    for hdr_ver in ("v3", "v2"):
                        wdoc = f"#record_gates_txn_{hdr_ver}\n{part_ln}"
                        c_parsed = CHECKER._parse_gate_wal_document(wdoc)
                        r_parsed = RECORDER._parse_gate_wal_document(wdoc)
                        self.assertEqual(c_parsed, r_parsed)
                        self.assertEqual(c_parsed[0], hdr_ver)
                        self.assertTrue(c_parsed[3])
                (rg_cand_be / ".record_gates.txn").write_text(
                    "#record_gates_txn_v3\n12 34 .tmp.gates-local-1d-1t.guard.g9 gates-loc",
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError) as gd_tr_exc:
                    CHECKER._verify_no_uncommitted_gate_wal("cand", rg_cand_be)
                self.assertIn("uncommitted gate transaction WAL", str(gd_tr_exc.exception))
                RECORDER.recover_uncommitted_gate_txn(rg_cand_be, dir_fd=pinned_dfd_be)
                self.assertFalse((rg_cand_be / ".record_gates.txn").exists())

                # KeyboardInterrupt right after os.fsync(txn_fd) persists COMMITTED\n in
                # commit_new_files_transaction NEVER unlinks the newly committed outputs, leaves
                # .record_gates.txn intact for _verify_no_uncommitted_gate_wal to accept, and
                # subsequent recover_uncommitted_gate_txn cleans .tmp.* + .record_gates.txn!
                orig_fsync_be = os.fsync

                def kbint_after_committed_wal_fsync(fd_arg):
                    ret_fs = orig_fsync_be(fd_arg)
                    wal_f_be = rg_cand_be / ".record_gates.txn"
                    if wal_f_be.is_file():
                        st_f = os.fstat(fd_arg)
                        st_w = os.lstat(wal_f_be)
                        if (
                            int(st_f.st_dev) == int(st_w.st_dev)
                            and int(st_f.st_ino) == int(st_w.st_ino)
                            and wal_f_be.read_text(encoding="utf-8").endswith(
                                "COMMITTED\n"
                            )
                        ):
                            raise KeyboardInterrupt(
                                "simulated Ctrl-C right after COMMITTED fsync"
                            )
                    return ret_fs

                with mock.patch("os.fsync", side_effect=kbint_after_committed_wal_fsync):
                    with self.assertRaises(KeyboardInterrupt):
                        RECORDER.commit_new_files_transaction(
                            [
                                (rg_cand_be / "pbench-launch", b"committed-bin\n", 0o755),
                                (rg_cand_be / "gates.json", b'{"ok":true}\n', 0o644),
                            ],
                            txn_dir=rg_cand_be,
                            pinned_dir_fd=pinned_dfd_be,
                        )
                self.assertTrue((rg_cand_be / "pbench-launch").is_file())
                self.assertTrue((rg_cand_be / "gates.json").is_file())
                self.assertTrue((rg_cand_be / ".record_gates.txn").is_file())
                CHECKER._verify_no_uncommitted_gate_wal("cand", rg_cand_be)
                RECORDER.recover_uncommitted_gate_txn(rg_cand_be, dir_fd=pinned_dfd_be)
                self.assertTrue((rg_cand_be / "pbench-launch").is_file())
                self.assertTrue((rg_cand_be / "gates.json").is_file())
                self.assertFalse((rg_cand_be / ".record_gates.txn").exists())
                self.assertEqual(list(rg_cand_be.glob(".tmp.*")), [])
                (rg_cand_be / "pbench-launch").unlink()
                (rg_cand_be / "gates.json").unlink()

                # (Round 58-P2) KeyboardInterrupt during lease/FD close in finally AFTER
                # committed == True stops immediately without calling _unlink_owned_path on
                # any remaining .tmp.* or .record_gates.txn!
                orig_os_close_be = os.close
                orig_unlink_owned_be = RECORDER._unlink_owned_path
                kbint_close_fired_be = False
                skipped_first_tmp_unlink_be = False
                post_kbint_unlinks_be: list[str] = []

                def spy_unlink_owned_be(p_arg, exp_di_arg, *, dir_fd=None):
                    nonlocal skipped_first_tmp_unlink_be
                    if kbint_close_fired_be:
                        post_kbint_unlinks_be.append(pathlib.Path(p_arg).name)
                    if (
                        not skipped_first_tmp_unlink_be
                        and pathlib.Path(p_arg).name.startswith(".tmp.")
                    ):
                        skipped_first_tmp_unlink_be = True
                        return False
                    return orig_unlink_owned_be(p_arg, exp_di_arg, dir_fd=dir_fd)

                def kbint_on_leased_output_close(fd_arg):
                    nonlocal kbint_close_fired_be
                    wal_f_be = rg_cand_be / ".record_gates.txn"
                    trigger = False
                    if (
                        not kbint_close_fired_be
                        and wal_f_be.is_file()
                        and (rg_cand_be / "pbench-launch").is_file()
                    ):
                        try:
                            st_c = os.fstat(fd_arg)
                            st_p = os.lstat(rg_cand_be / "pbench-launch")
                            if (
                                int(st_c.st_dev) == int(st_p.st_dev)
                                and int(st_c.st_ino) == int(st_p.st_ino)
                                and wal_f_be.read_text(encoding="utf-8").endswith(
                                    "COMMITTED\n"
                                )
                            ):
                                kbint_close_fired_be = True
                                trigger = True
                        except OSError:
                            pass
                    orig_os_close_be(fd_arg)
                    if trigger:
                        raise KeyboardInterrupt(
                            "simulated Ctrl-C while closing leased output FD post-commit"
                        )

                with (
                    mock.patch.object(
                        RECORDER, "_unlink_owned_path", side_effect=spy_unlink_owned_be
                    ),
                    mock.patch("os.close", side_effect=kbint_on_leased_output_close),
                ):
                    with self.assertRaises(KeyboardInterrupt):
                        RECORDER.commit_new_files_transaction(
                            [
                                (rg_cand_be / "pbench-launch", b"committed-bin\n", 0o755),
                                (rg_cand_be / "gates.json", b'{"ok":true}\n', 0o644),
                            ],
                            txn_dir=rg_cand_be,
                            pinned_dir_fd=pinned_dfd_be,
                        )
                self.assertTrue(kbint_close_fired_be)
                self.assertEqual(post_kbint_unlinks_be, [])
                self.assertEqual(len(list(rg_cand_be.glob(".tmp.*"))), 1)
                self.assertTrue((rg_cand_be / ".record_gates.txn").is_file())
                RECORDER.recover_uncommitted_gate_txn(rg_cand_be, dir_fd=pinned_dfd_be)
                self.assertEqual(list(rg_cand_be.glob(".tmp.*")), [])
                self.assertFalse((rg_cand_be / ".record_gates.txn").exists())
                self.assertTrue((rg_cand_be / "pbench-launch").is_file())
                self.assertTrue((rg_cand_be / "gates.json").is_file())
                (rg_cand_be / "pbench-launch").unlink()
                (rg_cand_be / "gates.json").unlink()

                # (Round 58-P3) Partial footer write ("COMMI" + ENOSPC) inside actual
                # commit_new_files_transaction leaves outputs, remaining .tmp.*, and WAL untouched
                # on disk until recover_uncommitted_gate_txn rolls them back!
                orig_wab_short_be = RECORDER.write_all_bytes
                skipped_tmp_pf_be = False

                def skip_one_tmp_unlink_pf(p_arg, exp_di_arg, *, dir_fd=None):
                    nonlocal skipped_tmp_pf_be
                    if (
                        not skipped_tmp_pf_be
                        and pathlib.Path(p_arg).name.startswith(".tmp.")
                    ):
                        skipped_tmp_pf_be = True
                        return False
                    return orig_unlink_owned_be(p_arg, exp_di_arg, dir_fd=dir_fd)

                def partial_footer_enospc(fd_arg, payload_arg, path_arg):
                    if payload_arg == b"COMMITTED\n":
                        os.write(fd_arg, b"COMMI")
                        raise OSError(
                            errno.ENOSPC, "simulated ENOSPC mid-COMMITTED footer"
                        )
                    return orig_wab_short_be(fd_arg, payload_arg, path_arg)

                with (
                    mock.patch.object(
                        RECORDER, "_unlink_owned_path", side_effect=skip_one_tmp_unlink_pf
                    ),
                    mock.patch.object(
                        RECORDER, "write_all_bytes", side_effect=partial_footer_enospc
                    ),
                ):
                    with self.assertRaises(OSError) as pf_exc:
                        RECORDER.commit_new_files_transaction(
                            [
                                (rg_cand_be / "pbench-launch", b"uncomm-bin\n", 0o755),
                                (rg_cand_be / "gates.json", b'{"uncomm":true}\n', 0o644),
                            ],
                            txn_dir=rg_cand_be,
                            pinned_dir_fd=pinned_dfd_be,
                        )
                self.assertEqual(pf_exc.exception.errno, errno.ENOSPC)
                self.assertTrue((rg_cand_be / "pbench-launch").is_file())
                self.assertTrue((rg_cand_be / "gates.json").is_file())
                self.assertEqual(len(list(rg_cand_be.glob(".tmp.*"))), 1)
                self.assertTrue((rg_cand_be / ".record_gates.txn").is_file())
                self.assertTrue(
                    (rg_cand_be / ".record_gates.txn")
                    .read_text(encoding="utf-8")
                    .endswith("COMMI")
                )
                with self.assertRaises(ValueError):
                    CHECKER._verify_no_uncommitted_gate_wal("cand", rg_cand_be)
                RECORDER.recover_uncommitted_gate_txn(rg_cand_be, dir_fd=pinned_dfd_be)
                self.assertFalse((rg_cand_be / "pbench-launch").exists())
                self.assertFalse((rg_cand_be / "gates.json").exists())
                self.assertFalse((rg_cand_be / ".record_gates.txn").exists())
                self.assertEqual(list(rg_cand_be.glob(".tmp.*")), [])

                # (Round 58-P1) record_run.py handle_post_measurement_gates_and_check recovers
                # a child record_gates.py that exited non-zero AFTER persisting COMMITTED\n
                # without disqualifying run_dir, preserves run_dir on unrecoverable WAL, and
                # disqualifies only on genuine uncommitted deterministic failure!
                disq_reasons_be: list[str] = []
                guard_names_be = [p.name for p in sorted(pub_cand.glob("gates-*.guard"))]
                all_gate_fnames_be = [
                    "pbench-launch",
                    "Cargo.lock.resolved",
                    "suite.yaml",
                    *guard_names_be,
                    "gates.json",
                ]
                wal_rec_lines_be: list[str] = []
                for idx_cp, fname_cp in enumerate(all_gate_fnames_be):
                    shutil.copy2(pub_cand / fname_cp, rg_cand_be / fname_cp)
                    st_cp = os.lstat(rg_cand_be / fname_cp)
                    tname_cp = f".tmp.{fname_cp}.l{idx_cp}"
                    if fname_cp == "gates.json":
                        (rg_cand_be / tname_cp).hardlink_to(rg_cand_be / fname_cp)
                    wal_rec_lines_be.append(
                        f"{int(st_cp.st_dev)} {int(st_cp.st_ino)} {tname_cp} {fname_cp}\n"
                    )
                (rg_cand_be / ".record_gates.txn").write_text(
                    "#record_gates_txn_v3\n"
                    + "".join(wal_rec_lines_be)
                    + "COMMITTED\n",
                    encoding="utf-8",
                )
                orig_subp_run_be = subprocess.run

                def fake_rg_child_interrupted_post_commit(cmd_arg, *s_a, **s_kw):
                    if any("record_gates.py" in str(x) for x in cmd_arg):
                        return subprocess.CompletedProcess(cmd_arg, 130)
                    return orig_subp_run_be(cmd_arg, *s_a, **s_kw)

                with mock.patch(
                    "subprocess.run", side_effect=fake_rg_child_interrupted_post_commit
                ):
                    rc_post_be = RUNNER.handle_post_measurement_gates_and_check(
                        root=pub_repo,
                        run_dir=rg_cand_be,
                        rec_suite_id="pencil-local",
                        binary_path=str(rg_cand_be / "pbench-launch"),
                        gates_yaml=pub_repo / "benchmarks" / "t0-gates.yaml",
                        recorded_commit=cand_gates_be["library_commit"],
                        t0_sha=T0_SHA,
                        recorder=RECORDER,
                        discard_and_disqualify_candidate=disq_reasons_be.append,
                    )
                self.assertIsNone(rc_post_be)
                self.assertEqual(disq_reasons_be, [])
                self.assertTrue((rg_cand_be / "gates.json").is_file())
                self.assertFalse((rg_cand_be / ".record_gates.txn").exists())
                self.assertEqual(list(rg_cand_be.glob(".tmp.*")), [])

                # Unrecoverable WAL preserves rg_cand_be without disqualifying:
                (rg_cand_be / ".record_gates.txn").write_text(
                    "CORRUPT_HEADERLESS_WAL\n", encoding="utf-8"
                )
                with mock.patch(
                    "subprocess.run", side_effect=fake_rg_child_interrupted_post_commit
                ):
                    rc_unrec_be = RUNNER.handle_post_measurement_gates_and_check(
                        root=pub_repo,
                        run_dir=rg_cand_be,
                        rec_suite_id="pencil-local",
                        binary_path=str(rg_cand_be / "pbench-launch"),
                        gates_yaml=pub_repo / "benchmarks" / "t0-gates.yaml",
                        recorded_commit=cand_gates_be["library_commit"],
                        t0_sha=T0_SHA,
                        recorder=RECORDER,
                        discard_and_disqualify_candidate=disq_reasons_be.append,
                    )
                self.assertEqual(rc_unrec_be, 130)
                self.assertEqual(disq_reasons_be, [])
                self.assertTrue(rg_cand_be.is_dir())
                for fname_rm in (
                    ".record_gates.txn",
                    *all_gate_fnames_be,
                ):
                    (rg_cand_be / fname_rm).unlink(missing_ok=True)

                # Deterministic uncommitted exit 1 keeps per-run gate lock held continuously
                # into discard_and_disqualify_candidate(held_gate_lock_fd=..., require_no_gates_json=True):
                lock_held_inside_discard_be = False

                def record_disq_and_verify_lock(
                    reason_arg, *, held_gate_lock_fd=None, require_no_gates_json=False
                ):
                    nonlocal lock_held_inside_discard_be
                    self.assertIsNotNone(held_gate_lock_fd)
                    self.assertTrue(require_no_gates_json)
                    glock_p = RECORDER.fixed_gate_lock_path(
                        pub_repo.resolve(), rg_cand_be
                    )
                    probe_fd = os.open(str(glock_p), os.O_RDWR)
                    try:
                        with self.assertRaises(BlockingIOError):
                            fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        lock_held_inside_discard_be = True
                    finally:
                        os.close(probe_fd)
                    disq_reasons_be.append(reason_arg)

                def fake_rg_child_det_fail(cmd_arg, *s_a, **s_kw):
                    if any("record_gates.py" in str(x) for x in cmd_arg):
                        return subprocess.CompletedProcess(cmd_arg, 1)
                    return orig_subp_run_be(cmd_arg, *s_a, **s_kw)

                with mock.patch(
                    "subprocess.run", side_effect=fake_rg_child_det_fail
                ):
                    rc_det_be = RUNNER.handle_post_measurement_gates_and_check(
                        root=pub_repo,
                        run_dir=rg_cand_be,
                        rec_suite_id="pencil-local",
                        binary_path=str(rg_cand_be / "pbench-launch"),
                        gates_yaml=pub_repo / "benchmarks" / "t0-gates.yaml",
                        recorded_commit=cand_gates_be["library_commit"],
                        t0_sha=T0_SHA,
                        recorder=RECORDER,
                        discard_and_disqualify_candidate=record_disq_and_verify_lock,
                    )
                self.assertEqual(rc_det_be, 1)
                self.assertTrue(lock_held_inside_discard_be)
                self.assertEqual(disq_reasons_be, ["record_gates_exit_1"])

                # (Round 60/61-P1) Transient checker execution errors — BOTH ENOSPC during
                # temp CSV staging AND EMFILE/ENOMEM inside check_comparability() git spawn
                # when baseline vs candidate harness.commit differ — return exit code 3
                # (VERDICT: ERROR) from CHECKER.main(), and handle_post_measurement_gates_and_check
                # running the REAL check_t0_gates.py subprocess preserves run_dir on disk!
                orig_hm_match_be = CHECKER.harness_measurement_sources_match
                emfile_git_fired_be = False

                def fail_git_cat_with_emfile(cmd_arg, *s_a, **s_kw):
                    nonlocal emfile_git_fired_be
                    if (
                        isinstance(cmd_arg, list)
                        and len(cmd_arg) >= 4
                        and cmd_arg[0] == "git"
                        and "cat-file" in cmd_arg
                    ):
                        emfile_git_fired_be = True
                        raise OSError(errno.EMFILE, "simulated EMFILE in check_comparability git")
                    return orig_subp_run_be(cmd_arg, *s_a, **s_kw)

                # Force check_comparability -> harness_measurement_sources_match to spawn git
                # by invoking harness_measurement_sources_match with distinct SHAs when called:
                def force_distinct_harness_sha_in_comp(repo_r, base_cm, cand_cm):
                    alt_cm = (
                        "0" * 40 if cand_cm != ("0" * 40) else ("1" * 40)
                    )
                    return orig_hm_match_be(repo_r, base_cm, alt_cm)

                err_buf_em_be = io.StringIO()
                with (
                    mock.patch.object(
                        CHECKER,
                        "harness_measurement_sources_match",
                        side_effect=force_distinct_harness_sha_in_comp,
                    ),
                    mock.patch("subprocess.run", side_effect=fail_git_cat_with_emfile),
                    contextlib.redirect_stderr(err_buf_em_be),
                ):
                    em_main_rc = CHECKER.main(
                        [
                            "--gates",
                            str(pub_repo / "benchmarks" / "t0-gates.yaml"),
                            "--baseline-run",
                            str(pub_t0),
                            "--candidate-run",
                            str(pub_cand),
                        ]
                    )
                self.assertTrue(emfile_git_fired_be)
                self.assertEqual(em_main_rc, 3)
                self.assertIn("VERDICT: ERROR", err_buf_em_be.getvalue())

                # Real unstubbed check_t0_gates.py child process hitting a transient host
                # EMFILE ("Too many open files") in git exits 3 (VERDICT: ERROR) across the
                # actual OS process boundary and handle_post_measurement_gates_and_check
                # preserves pub_cand without disqualifying!
                fake_git_bin_be = pathlib.Path(tmp) / "fake_emfile_git_bin_be"
                fake_git_bin_be.mkdir(parents=True, exist_ok=True)
                fake_git_exe_be = fake_git_bin_be / "git"
                fake_git_exe_be.write_text(
                    "#!/bin/sh\necho 'fatal: pipe: Too many open files' >&2\nexit 128\n",
                    encoding="utf-8",
                )
                fake_git_exe_be.chmod(0o755)
                disq_tr_be: list[str] = []

                def real_chk_with_emfile_git(cmd_arg, *s_a, **s_kw):
                    if any("record_gates.py" in str(x) for x in cmd_arg):
                        return subprocess.CompletedProcess(cmd_arg, 0)
                    if any("check_t0_gates.py" in str(x) for x in cmd_arg):
                        s_kw = {
                            **s_kw,
                            "env": {
                                **os.environ,
                                "PATH": f"{fake_git_bin_be}:{os.environ.get('PATH', '')}",
                            },
                        }
                    return orig_subp_run_be(cmd_arg, *s_a, **s_kw)

                with mock.patch(
                    "subprocess.run", side_effect=real_chk_with_emfile_git
                ):
                    rc_tr_chk_be = RUNNER.handle_post_measurement_gates_and_check(
                        root=pub_repo,
                        run_dir=pub_cand,
                        rec_suite_id="pencil-local",
                        binary_path=str(pub_cand / "pbench-launch"),
                        gates_yaml=pub_repo / "benchmarks" / "t0-gates.yaml",
                        recorded_commit=cand_gates_be["library_commit"],
                        t0_sha=T0_SHA,
                        recorder=RECORDER,
                        discard_and_disqualify_candidate=disq_tr_be.append,
                    )
                self.assertEqual(rc_tr_chk_be, 3)
                self.assertEqual(disq_tr_be, [])
                self.assertTrue(pub_cand.is_dir())
                shutil.rmtree(fake_git_bin_be, ignore_errors=True)

                # Even an unexpected exit 1 from check_t0_gates.py lacking "VERDICT: FAIL"
                # (e.g. interpreter startup crash) preserves pub_cand without disqualifying!
                def crash_chk_without_verdict(cmd_arg, *s_a, **s_kw):
                    if any("record_gates.py" in str(x) for x in cmd_arg):
                        return subprocess.CompletedProcess(cmd_arg, 0)
                    if any("check_t0_gates.py" in str(x) for x in cmd_arg):
                        return subprocess.CompletedProcess(
                            cmd_arg, 1, stdout="", stderr="Traceback: startup MemoryError\n"
                        )
                    return orig_subp_run_be(cmd_arg, *s_a, **s_kw)

                with mock.patch(
                    "subprocess.run", side_effect=crash_chk_without_verdict
                ):
                    rc_cr_chk_be = RUNNER.handle_post_measurement_gates_and_check(
                        root=pub_repo,
                        run_dir=pub_cand,
                        rec_suite_id="pencil-local",
                        binary_path=str(pub_cand / "pbench-launch"),
                        gates_yaml=pub_repo / "benchmarks" / "t0-gates.yaml",
                        recorded_commit=cand_gates_be["library_commit"],
                        t0_sha=T0_SHA,
                        recorder=RECORDER,
                        discard_and_disqualify_candidate=disq_tr_be.append,
                    )
                self.assertEqual(rc_cr_chk_be, 1)
                self.assertEqual(disq_tr_be, [])
                self.assertTrue(pub_cand.is_dir())

                # (Round 62-P2) "VERDICT: FAIL" quoted above a traceback is not the verdict line.
                def quoted_verdict_then_crash(cmd_arg, *s_a, **s_kw):
                    if any("record_gates.py" in str(x) for x in cmd_arg):
                        return subprocess.CompletedProcess(cmd_arg, 0)
                    if any("check_t0_gates.py" in str(x) for x in cmd_arg):
                        return subprocess.CompletedProcess(
                            cmd_arg,
                            1,
                            stdout="",
                            stderr="note: 'VERDICT: FAIL'\nVERDICT: FAIL\nTraceback ...\nRuntimeError: boom\n",
                        )
                    return orig_subp_run_be(cmd_arg, *s_a, **s_kw)

                with mock.patch("subprocess.run", side_effect=quoted_verdict_then_crash):
                    rc_qv_be = RUNNER.handle_post_measurement_gates_and_check(
                        root=pub_repo,
                        run_dir=pub_cand,
                        rec_suite_id="pencil-local",
                        binary_path=str(pub_cand / "pbench-launch"),
                        gates_yaml=pub_repo / "benchmarks" / "t0-gates.yaml",
                        recorded_commit=cand_gates_be["library_commit"],
                        t0_sha=T0_SHA,
                        recorder=RECORDER,
                        discard_and_disqualify_candidate=disq_tr_be.append,
                    )
                self.assertEqual(rc_qv_be, 1)
                self.assertEqual(disq_tr_be, [])
                self.assertTrue(pub_cand.is_dir())

                # (Round 65-P2) A quoted "VERDICT: ERROR" above a final FAIL still disqualifies.
                def quoted_error_then_fail(cmd_arg, *s_a, **s_kw):
                    if any("record_gates.py" in str(x) for x in cmd_arg):
                        return subprocess.CompletedProcess(cmd_arg, 0)
                    if any("check_t0_gates.py" in str(x) for x in cmd_arg):
                        return subprocess.CompletedProcess(
                            cmd_arg, 1, stdout="",
                            stderr="validation error: yaml near\nVERDICT: ERROR\nVERDICT: FAIL\n",
                        )
                    return orig_subp_run_be(cmd_arg, *s_a, **s_kw)

                disq_qe_be: list[str] = []
                with mock.patch("subprocess.run", side_effect=quoted_error_then_fail):
                    rc_qe_be = RUNNER.handle_post_measurement_gates_and_check(
                        root=pub_repo,
                        run_dir=pub_cand,
                        rec_suite_id="pencil-local",
                        binary_path=str(pub_cand / "pbench-launch"),
                        gates_yaml=pub_repo / "benchmarks" / "t0-gates.yaml",
                        recorded_commit=cand_gates_be["library_commit"],
                        t0_sha=T0_SHA,
                        recorder=RECORDER,
                        discard_and_disqualify_candidate=lambda r, **_kw: disq_qe_be.append(r),
                    )
                self.assertEqual(rc_qe_be, 1)
                self.assertEqual(disq_qe_be, ["check_t0_gates_exit_1"])

                # (Round 60-P2) Directory fsync failure BEFORE WAL unlink during staging-failure
                # rollback retains .record_gates.txn on disk so crash recovery can re-run!
                orig_stage_keep_fs_be = RECORDER._stage_temp_file_keep_fd
                stage_calls_fs_be = 0

                def fail_second_stage_fs_be(*s_args, **s_kwargs):
                    nonlocal stage_calls_fs_be
                    stage_calls_fs_be += 1
                    if stage_calls_fs_be == 2:
                        raise OSError(
                            errno.ENOSPC, "simulated ENOSPC on second staged file"
                        )
                    return orig_stage_keep_fs_be(*s_args, **s_kwargs)

                def fail_dir_fsync_on_rollback_be(fd_arg):
                    if stage_calls_fs_be >= 2 and fd_arg == pinned_dfd_be:
                        raise OSError(
                            errno.EIO,
                            "simulated dir fsync EIO before staging-rollback WAL unlink",
                        )
                    return orig_fsync_be(fd_arg)

                with (
                    mock.patch.object(
                        RECORDER,
                        "_stage_temp_file_keep_fd",
                        side_effect=fail_second_stage_fs_be,
                    ),
                    mock.patch("os.fsync", side_effect=fail_dir_fsync_on_rollback_be),
                ):
                    with self.assertRaises(OSError) as st_fs_exc:
                        RECORDER.commit_new_files_transaction(
                            [
                                (rg_cand_be / "pbench-launch", b"bin\n", 0o755),
                                (rg_cand_be / "gates.json", b"{}\n", 0o644),
                            ],
                            txn_dir=rg_cand_be,
                            pinned_dir_fd=pinned_dfd_be,
                        )
                self.assertEqual(st_fs_exc.exception.errno, errno.ENOSPC)
                self.assertTrue((rg_cand_be / ".record_gates.txn").is_file())
                RECORDER.recover_uncommitted_gate_txn(rg_cand_be, dir_fd=pinned_dfd_be)
                self.assertFalse((rg_cand_be / ".record_gates.txn").exists())

                # Staging failure on the 2nd entry (after entry 0 staged) raises the original
                # OSError (not UnboundLocalError!), cleans staged .tmp.* & WAL, and leaks 0 FDs!
                orig_stage_keep_be = RECORDER._stage_temp_file_keep_fd
                stage_calls_be = 0

                def fail_second_stage_be(*s_args, **s_kwargs):
                    nonlocal stage_calls_be
                    stage_calls_be += 1
                    if stage_calls_be == 2:
                        raise OSError(errno.ENOSPC, "simulated ENOSPC on second staged file")
                    return orig_stage_keep_be(*s_args, **s_kwargs)

                fds_before_st_be = set(os.listdir("/proc/self/fd"))
                with mock.patch.object(
                    RECORDER,
                    "_stage_temp_file_keep_fd",
                    side_effect=fail_second_stage_be,
                ):
                    with self.assertRaises(OSError) as st2_exc:
                        RECORDER.commit_new_files_transaction(
                            [
                                (rg_cand_be / "pbench-launch", b"bin\n", 0o755),
                                (rg_cand_be / "gates.json", b"{}\n", 0o644),
                            ],
                            txn_dir=rg_cand_be,
                            pinned_dir_fd=pinned_dfd_be,
                        )
                self.assertEqual(st2_exc.exception.errno, errno.ENOSPC)
                self.assertFalse((rg_cand_be / ".record_gates.txn").exists())
                self.assertEqual(list(rg_cand_be.glob(".tmp.*")), [])
                self.assertEqual(set(os.listdir("/proc/self/fd")), fds_before_st_be)

                for uncomm_footer in ("", "COMMI"):
                    (rg_cand_be / "pbench-launch").write_bytes(b"unverified-launch")
                    (rg_cand_be / "gates.json").write_bytes(b"{}")
                    st_unv_pb = os.lstat(rg_cand_be / "pbench-launch")
                    st_unv_gj = os.lstat(rg_cand_be / "gates.json")
                    (rg_cand_be / ".record_gates.txn").write_text(
                        "#record_gates_txn_v3\n"
                        f"{int(st_unv_pb.st_dev)} {int(st_unv_pb.st_ino)} .tmp.pbench-launch.unv1 pbench-launch\n"
                        f"{int(st_unv_gj.st_dev)} {int(st_unv_gj.st_ino)} .tmp.gates.json.unv2 gates.json\n"
                        + uncomm_footer,
                        encoding="utf-8",
                    )
                    RECORDER.recover_uncommitted_gate_txn(
                        rg_cand_be, dir_fd=pinned_dfd_be
                    )
                    self.assertFalse((rg_cand_be / "gates.json").exists())
                    self.assertFalse((rg_cand_be / "pbench-launch").exists())
                    self.assertFalse((rg_cand_be / ".record_gates.txn").exists())

                # Replacing gates.json output right after _link_staged_temp_file before COMMITTED
                # also aborts and rolls back sidecars!
                def replace_gates_output_after_link(
                    tmp_p_arg, dest_arg, exp_di_arg, **l_kw
                ):
                    orig_link_staged_be(tmp_p_arg, dest_arg, exp_di_arg, **l_kw)
                    if pathlib.Path(dest_arg).name == "gates.json":
                        ext_gj = rg_cand_be / ".forged_gates_tmp"
                        ext_gj.write_bytes(b'{"forged": true}\n')
                        os.replace(ext_gj, rg_cand_be / "gates.json")

                (rg_cand_be / "binary-info.txt").write_bytes(orig_binfo_be)
                with (
                    mock.patch.object(
                        RECORDER,
                        "collect_live_host_state",
                        return_value=dict(cand_manifest_be["host"]),
                    ),
                    mock.patch.object(
                        RECORDER,
                        "collect_measured_cpu_policies",
                        return_value=dict(cand_cpupol_be),
                    ),
                    mock.patch.object(
                        RECORDER,
                        "verify_clean_matching_measurement_harness",
                        return_value=None,
                    ),
                    mock.patch.object(
                        RECORDER,
                        "_link_staged_temp_file",
                        side_effect=replace_gates_output_after_link,
                    ),
                    self.assertRaises(SystemExit) as rg_out_exc,
                ):
                    RECORDER._run_record_gates_with_snapshot(
                        args=argparse.Namespace(
                            suite_id="pencil-local",
                            run_dir=str(rg_cand_be),
                            out=None,
                            unpinned=True,
                            allow_dirty=False,
                            allow_nonrelease=False,
                        ),
                        out_path=rg_cand_be / "gates.json",
                        root=pub_repo,
                        suite={"runs": []},
                        suite_sha256=cand_manifest_be["suite_sha256"],
                        suite_raw_bytes=(
                            pub_repo / "benchmarks" / "suites" / "pencil-local.yaml"
                        ).read_bytes(),
                        staged_launch=pub_cand / "pbench-launch",
                        binary_bytes=(pub_cand / "pbench-launch").read_bytes(),
                        lock_bytes=(pub_cand / "Cargo.lock.resolved").read_bytes(),
                        binary_sha256=cand_gates_be["binary_sha256"],
                        pbench_elf_sha256=cand_gates_be["pbench_elf_sha256"],
                        resolved_lock_sha256=cand_gates_be["resolved_lock_sha256"],
                        ident={
                            k: cand_gates_be[k]
                            for k in (
                                "library_commit",
                                "library_dirty",
                                "build_profile",
                                "build_rustc",
                                "build_codegen_sha256",
                                "mpi_library_version",
                                "mpi_library_sha256",
                                "fftw_available",
                                "fftw_f64_version",
                                "fftw_f64_sha256",
                                "fftw_f32_version",
                                "fftw_f32_sha256",
                                "t0_baseline_run",
                                "t0_baseline_evidence_sha256",
                                "t0_registration_commit",
                            )
                            if k in cand_gates_be
                        },
                        pinned_dir_fd=pinned_dfd_be,
                        preloaded_checker=CHECKER,
                    )
                self.assertIn("replaced concurrently before WAL commit", str(rg_out_exc.exception))
                self.assertFalse((rg_cand_be / "pbench-launch").exists())
                self.assertFalse((rg_cand_be / ".record_gates.txn").exists())
                (rg_cand_be / "gates.json").unlink(missing_ok=True)

                # Failing final_pre_commit_check AFTER gates.json is linked + fsync(eff_dir_fd)
                # aborts BEFORE writing COMMITTED\n and rolls back gates.json + all sidecars + WAL!
                saw_committed_bytes_be = False
                orig_write_all_bytes_be = RECORDER.write_all_bytes

                def spy_wal_writes_be(fd_arg, payload_arg, path_arg):
                    nonlocal saw_committed_bytes_be
                    if b"COMMITTED" in payload_arg:
                        saw_committed_bytes_be = True
                    return orig_write_all_bytes_be(fd_arg, payload_arg, path_arg)

                def fail_final_pre_commit_after_gates_link():
                    if (rg_cand_be / "gates.json").is_file():
                        # WAL exists on disk right now without COMMITTED\n!
                        self.assertNotIn(
                            "COMMITTED",
                            (rg_cand_be / ".record_gates.txn").read_text(
                                encoding="utf-8"
                            ),
                        )
                        sys.exit("ERROR: simulated canonical path swap right before COMMITTED")

                with (
                    mock.patch.object(
                        RECORDER,
                        "collect_live_host_state",
                        return_value=dict(cand_manifest_be["host"]),
                    ),
                    mock.patch.object(
                        RECORDER,
                        "collect_measured_cpu_policies",
                        return_value=dict(cand_cpupol_be),
                    ),
                    mock.patch.object(
                        RECORDER,
                        "verify_clean_matching_measurement_harness",
                        return_value=None,
                    ),
                    mock.patch.object(
                        RECORDER,
                        "write_all_bytes",
                        side_effect=spy_wal_writes_be,
                    ),
                    self.assertRaises(SystemExit) as rg_fpc_exc,
                ):
                    RECORDER._run_record_gates_with_snapshot(
                        args=argparse.Namespace(
                            suite_id="pencil-local",
                            run_dir=str(rg_cand_be),
                            out=None,
                            unpinned=True,
                            allow_dirty=False,
                            allow_nonrelease=False,
                        ),
                        out_path=rg_cand_be / "gates.json",
                        root=pub_repo,
                        suite={"runs": []},
                        suite_sha256=cand_manifest_be["suite_sha256"],
                        suite_raw_bytes=(
                            pub_repo / "benchmarks" / "suites" / "pencil-local.yaml"
                        ).read_bytes(),
                        staged_launch=pub_cand / "pbench-launch",
                        binary_bytes=(pub_cand / "pbench-launch").read_bytes(),
                        lock_bytes=(pub_cand / "Cargo.lock.resolved").read_bytes(),
                        binary_sha256=cand_gates_be["binary_sha256"],
                        pbench_elf_sha256=cand_gates_be["pbench_elf_sha256"],
                        resolved_lock_sha256=cand_gates_be["resolved_lock_sha256"],
                        ident={
                            k: cand_gates_be[k]
                            for k in (
                                "library_commit",
                                "library_dirty",
                                "build_profile",
                                "build_rustc",
                                "build_codegen_sha256",
                                "mpi_library_version",
                                "mpi_library_sha256",
                                "fftw_available",
                                "fftw_f64_version",
                                "fftw_f64_sha256",
                                "fftw_f32_version",
                                "fftw_f32_sha256",
                                "t0_baseline_run",
                                "t0_baseline_evidence_sha256",
                                "t0_registration_commit",
                            )
                            if k in cand_gates_be
                        },
                        pinned_dir_fd=pinned_dfd_be,
                        pre_commit_check=fail_final_pre_commit_after_gates_link,
                        preloaded_checker=CHECKER,
                    )
                self.assertIn(
                    "simulated canonical path swap right before COMMITTED",
                    str(rg_fpc_exc.exception),
                )
                self.assertFalse(saw_committed_bytes_be)
                self.assertFalse((rg_cand_be / "gates.json").exists())
                self.assertFalse((rg_cand_be / "pbench-launch").exists())
                self.assertFalse((rg_cand_be / "Cargo.lock.resolved").exists())
                self.assertFalse((rg_cand_be / "suite.yaml").exists())
                self.assertFalse((rg_cand_be / ".record_gates.txn").exists())
            finally:
                os.close(pinned_dfd_be)
                cand_ledger.write_bytes(orig_cledger_b)
                shutil.rmtree(rg_cand_be, ignore_errors=True)

            #     (bf) build_for_pencil_rev.sh rejects Cargo config [env] overrides (including
            #          BINDGEN_EXTRA_CLANG_ARGS and reserved PBENCH_* force=true overrides even
            #          under PBENCH_ALLOW_NONRELEASE=1) and ambient CARGO_ENV_*:
            fake_chome_bf = pathlib.Path(tmp) / "fake_cargo_home_bf"
            fake_chome_bf.mkdir(parents=True, exist_ok=True)
            (fake_chome_bf / "config.toml").write_text(
                '[env]\nBINDGEN_EXTRA_CLANG_ARGS = "--fake"\n',
                encoding="utf-8",
            )
            proc_bf1 = subprocess.run(
                [
                    str(REPO_ROOT / "scripts" / "build_for_pencil_rev.sh"),
                    str(pub_repo / "extern" / "pencil-rs"),
                    str(pathlib.Path(tmp) / "bf1.env"),
                ],
                capture_output=True,
                text=True,
                check=False,
                env={
                    **os.environ,
                    "CARGO_HOME": str(fake_chome_bf),
                    "PBENCH_ALLOW_DIRTY": "1",
                },
            )
            self.assertNotEqual(proc_bf1.returncode, 0)
            self.assertIn("defines codegen/profile/include override", proc_bf1.stderr)

            (fake_chome_bf / "config.toml").write_text(
                '[env]\nPBENCH_CODEGEN_SHA256 = { value = "' + ("0" * 64) + '", force = true }\n',
                encoding="utf-8",
            )
            proc_bf2 = subprocess.run(
                [
                    str(REPO_ROOT / "scripts" / "build_for_pencil_rev.sh"),
                    str(pub_repo / "extern" / "pencil-rs"),
                    str(pathlib.Path(tmp) / "bf2.env"),
                ],
                capture_output=True,
                text=True,
                check=False,
                env={
                    **os.environ,
                    "CARGO_HOME": str(fake_chome_bf),
                    "PBENCH_ALLOW_DIRTY": "1",
                    "PBENCH_ALLOW_NONRELEASE": "1",
                },
            )
            self.assertNotEqual(proc_bf2.returncode, 0)
            self.assertIn("reserved PBENCH_* [env] key", proc_bf2.stderr)

            # Even under PBENCH_ALLOW_NONRELEASE=1, Cargo config `include`, `paths`, and `source`
            # are unconditionally forbidden!
            for uncond_cfg in (
                'include = ["sneaky_included.toml"]\n',
                'paths = ["/tmp/evil_local_crate"]\n',
            ):
                (fake_chome_bf / "config.toml").write_text(
                    uncond_cfg,
                    encoding="utf-8",
                )
                proc_bf2_inc = subprocess.run(
                    [
                        str(REPO_ROOT / "scripts" / "build_for_pencil_rev.sh"),
                        str(pub_repo / "extern" / "pencil-rs"),
                        str(pathlib.Path(tmp) / "bf2_inc.env"),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    env={
                        **os.environ,
                        "CARGO_HOME": str(fake_chome_bf),
                        "PBENCH_ALLOW_DIRTY": "1",
                        "PBENCH_ALLOW_NONRELEASE": "1",
                    },
                )
                self.assertNotEqual(proc_bf2_inc.returncode, 0)
                self.assertIn("unconditionally forbidden", proc_bf2_inc.stderr)
            shutil.rmtree(fake_chome_bf, ignore_errors=True)

            proc_bf3 = subprocess.run(
                [
                    str(REPO_ROOT / "scripts" / "build_for_pencil_rev.sh"),
                    str(pub_repo / "extern" / "pencil-rs"),
                    str(pathlib.Path(tmp) / "bf3.env"),
                ],
                capture_output=True,
                text=True,
                check=False,
                env={
                    **os.environ,
                    "CARGO_ENV_BINDGEN_EXTRA_CLANG_ARGS": "--sneaky",
                    "PBENCH_ALLOW_DIRTY": "1",
                },
            )
            self.assertNotEqual(proc_bf3.returncode, 0)
            self.assertIn("CARGO_ENV_BINDGEN_EXTRA_CLANG_ARGS", proc_bf3.stderr)

            # Building the exact same pencil-rs revision from two different checkout directory
            # paths (both explicitly checked out at T0_SHA) produces identical
            # build.codegen_sha256 so refreshed T0 and candidates remain 100% comparable!
            if (
                shutil.which("mpicc")
                and shutil.which("cargo")
                and (REPO_ROOT / "extern" / "pencil-rs" / ".git").exists()
            ):
                alt_checkout_a_bf = pathlib.Path(tmp) / "alt_t0_checkout_a_bf"
                alt_checkout_b_bf = pathlib.Path(tmp) / "alt_t0_checkout_b_bf"
                for alt_co_bf in (alt_checkout_a_bf, alt_checkout_b_bf):
                    subprocess.run(
                        [
                            "git",
                            "clone",
                            "-q",
                            "--local",
                            str(REPO_ROOT / "extern" / "pencil-rs"),
                            str(alt_co_bf),
                        ],
                        check=True,
                    )
                    subprocess.run(
                        [
                            "git",
                            "-C",
                            str(alt_co_bf),
                            "checkout",
                            "-q",
                            T0_SHA,
                        ],
                        check=True,
                    )
                out_env_a = pathlib.Path(tmp) / "co_a.env"
                out_env_b = pathlib.Path(tmp) / "co_b.env"
                for co_dir, co_env in (
                    (alt_checkout_a_bf, out_env_a),
                    (alt_checkout_b_bf, out_env_b),
                ):
                    (co_dir / ".cargo").mkdir(parents=True, exist_ok=True)
                    (co_dir / ".cargo" / "config.toml").write_text(
                        f'[env]\nCUSTOM_CHECKOUT_SUBDIR = "{co_dir.resolve()}/crates/pencil-fft"\n',
                        encoding="utf-8",
                    )
                    subprocess.run(
                        [
                            str(REPO_ROOT / "scripts" / "build_for_pencil_rev.sh"),
                            str(co_dir),
                            str(co_env),
                            "pbench-launch",
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                        env={
                            **os.environ,
                            "PBENCH_ALLOW_DIRTY": "1",
                            "PBENCH_ALLOW_NONRELEASE": "1",
                        },
                    )
                bin_a = [
                    ln.split("=", 1)[1].strip()
                    for ln in out_env_a.read_text(encoding="utf-8").splitlines()
                    if ln.startswith("BIN_DIR=")
                ][0]
                bin_b = [
                    ln.split("=", 1)[1].strip()
                    for ln in out_env_b.read_text(encoding="utf-8").splitlines()
                    if ln.startswith("BIN_DIR=")
                ][0]
                info_a = subprocess.check_output(
                    [str(pathlib.Path(bin_a) / "pbench-launch"), "info"], text=True
                )
                info_b = subprocess.check_output(
                    [str(pathlib.Path(bin_b) / "pbench-launch"), "info"], text=True
                )
                csha_a = dict(
                    ln.split("=", 1) for ln in info_a.splitlines() if "=" in ln
                )["build.codegen_sha256"]
                csha_b = dict(
                    ln.split("=", 1) for ln in info_b.splitlines() if "=" in ln
                )["build.codegen_sha256"]
                self.assertEqual(csha_a, csha_b)
                shutil.rmtree(alt_checkout_a_bf, ignore_errors=True)
                shutil.rmtree(alt_checkout_b_bf, ignore_errors=True)

            self.assertEqual(PUBLISHER.main([str(pub_cand)], root=pub_repo), 0)
            self.assertTrue(cand_pub_page.is_file())


class SetMedianNoiseRuleTests(unittest.TestCase):
    """pencil-benchmark#2: a minority of 15%-slow process sets must not flip the verdict."""

    NOISE = {
        "max_relative_half_iqr": 0.05,
        "min_samples_per_process": 7,
        "min_process_sets": 2,
        "set_median_suites": {"pencil-distributed": 8},
    }

    def manifest(self, suite_id: str, aa: int) -> dict:
        return {"suite_id": suite_id, "timing_policy": {"repetitions": 7}, "run_spec": {"aa": aa}}

    def sets(self, slow: int, total: int = 8) -> dict:
        return {("dist-3d", "cell"): [[1.15] * 7] * slow + [[1.0] * 7] * (total - slow)}

    def noisy(self, slow: int) -> list[str]:
        return CHECKER.check_noise(
            "t", self.manifest("pencil-distributed", 8), self.sets(slow), self.NOISE
        )

    def test_flags_three_to_seven_slow_sets_of_eight(self) -> None:
        # Half-IQR flags 3-5 slow sets; the slow-majority guard adds 6 and 7. All 8 slow is
        # one mode and cannot be told apart from a uniformly slower run.
        self.assertEqual([s for s in range(9) if self.noisy(s)], [3, 4, 5, 6, 7])

    def test_reports_both_modes(self) -> None:
        (msg,) = self.noisy(6)
        self.assertIn("6/8 slow retained set(s), fast mode 1.000000 ms, slow mode 1.150000 ms", msg)

    NOISY_SET = [1.0, 1.0, 1.3, 1.0, 1.3, 1.0, 1.3]  # relative half-IQR 0.15

    def test_outlier_sets_are_excluded_up_to_two(self) -> None:
        manifest = self.manifest("pencil-distributed", 8)
        key = ("dist-3d", "cell")
        two = {key: [self.NOISY_SET] * 2 + [[1.0] * 7] * 6}
        self.assertEqual(CHECKER.check_noise("t", manifest, two, self.NOISE), [])
        busy = {(2, "dist-3d", "cell")}
        (msg,) = CHECKER.check_noise("t", manifest, two, self.NOISE, busy)
        self.assertIn("outlier sets dist-3d/cell: 3/8 > 2", msg)
        self.assertIn("set2: post-run busy retry", msg)
        all_noisy = {key: [self.NOISY_SET] * 8}
        self.assertIsNone(json.loads(CHECKER.render_set_medians(all_noisy, 0.05, set()))["cells"]["dist-3d/cell"]["recorded_ms"])
        (msg,) = CHECKER.check_noise("t", manifest, all_noisy, self.NOISE)
        self.assertIn("outlier sets dist-3d/cell: 8/8 > 2", msg)
        # Slow majority is judged on the retained sets: 4 slow of 6 retained.
        slow = {key: [self.NOISY_SET] * 2 + [[1.15] * 7] * 4 + [[1.0] * 7] * 2}
        self.assertTrue(CHECKER.check_noise("t", manifest, slow, self.NOISE))

    def test_set_medians_artifact(self) -> None:
        key = ("dist-3d", "cell")
        sets = [self.NOISY_SET] + [[1.0] * 7] * 5 + [[1.15] * 7] * 2
        busy = {(6, "dist-3d", "cell")}
        doc = json.loads(CHECKER.render_set_medians({key: sets}, 0.05, busy))
        self.assertEqual((doc["excluded_sets"], doc["max_outlier_sets"]), (2, 2))
        cell = doc["cells"]["dist-3d/cell"]
        self.assertEqual(cell["set_medians_ms"][0], {"set": 0, "median_ms": 1.0, "outlier": "relative_half_iqr=0.1500"})
        self.assertEqual(cell["set_medians_ms"][6]["outlier"], "post-run busy retry")
        self.assertIsNone(cell["set_medians_ms"][7]["outlier"])
        self.assertEqual(
            (cell["full_median_ms"], cell["recorded_ms"], cell["outlier_sets"], cell["retained_sets"], cell["slow_sets"]),
            (1.0, 1.0, 2, 6, 1),
        )
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = pathlib.Path(tmp)
            manifest = self.manifest("pencil-distributed", 8)
            args = (manifest, {key: sets}, self.NOISE, busy)
            self.assertIn("missing", CHECKER.check_set_medians_file("b", run_dir, *args)[0])
            (run_dir / CHECKER.SET_MEDIANS_FILE).write_text(
                CHECKER.render_set_medians(args[1], 0.05, busy), encoding="utf-8"
            )
            self.assertEqual(CHECKER.check_set_medians_file("b", run_dir, *args), [])
            self.assertIn("differs", CHECKER.check_set_medians_file("b", run_dir, *args[:3], set())[0])
            (run_dir / CHECKER.SET_MEDIANS_FILE).write_text("{}\n", encoding="utf-8")
            self.assertIn("differs", CHECKER.check_set_medians_file("b", run_dir, *args)[0])
            local = (self.manifest("pencil-local", 2), args[1], self.NOISE, busy)
            self.assertEqual(CHECKER.check_set_medians_file("b", run_dir, *local), [])
            eio = OSError(errno.EIO, "simulated EIO")
            with unittest.mock.patch.object(CHECKER, "_read_regular_bytes_nofollow", side_effect=eio):
                with self.assertRaises(OSError):  # left to evaluate() as VERDICT: ERROR
                    CHECKER.check_set_medians_file("b", run_dir, *args)

    def test_busy_retry_sets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = pathlib.Path(tmp)
            (run_dir / "run6-dist-rank9-1t.guard").write_text("cpus 16 busy after run (attempt 1); discarding it\n")
            (run_dir / "run1-dist-3d-4t.guard").write_text("cpus 16-19 idle before and after (attempt 1)\n")
            (run_dir / "gates-dist-3d-4t.guard").write_text("busy after run\n")
            manifest = {"guards": {"logs": ["run6-dist-rank9-1t.guard", "run1-dist-3d-4t.guard", "gates-dist-3d-4t.guard"]}}
            self.assertEqual(CHECKER.busy_retry_sets("b", run_dir, manifest), {(6, "dist-rank9", "1")})
            gmeta = {"guard_logs": []}
            self.assertEqual(len(CHECKER.collect_post_run_busy_retries("b", run_dir, manifest, gmeta)), 2)
            (msg,) = CHECKER.collect_post_run_busy_retries("b", run_dir, manifest, gmeta, skip_timed=True)
            self.assertIn("gates-dist-3d-4t.guard", msg)

    def test_other_suites_keep_the_half_range(self) -> None:
        sets = {("local-3d", "cell"): [[1.15] * 7, [1.0] * 7]}
        self.assertTrue(CHECKER.check_noise("t", self.manifest("pencil-local", 2), sets, self.NOISE))

    def test_rejects_too_few_sets(self) -> None:
        with self.assertRaisesRegex(ValueError, "set_median_suites.pencil-distributed=8"):
            CHECKER.check_noise(
                "t", self.manifest("pencil-distributed", 2), self.sets(0, 2), self.NOISE
            )

    def test_cell_runtime(self) -> None:
        sets = [[1.0] * 3, [1.0] * 3, [9.0] * 7]
        self.assertEqual(CHECKER.cell_runtime_ms(sets, {}), 1.0)
        self.assertEqual(CHECKER.cell_runtime_ms(sets, None), 9.0)
        self.assertEqual(CHECKER.cell_runtime_ms(sets, {0: "x", 1: "x"}), 9.0)

if __name__ == "__main__":
    unittest.main()
