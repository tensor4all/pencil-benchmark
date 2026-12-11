#!/usr/bin/env python3
"""Pack checked E0 release observations for review under the trusted T0 policy."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

from check_t0_gates import (
    CPU_ENGINE_PEAK_FAMILIES,
    E0_FFT_BUILD_FIELDS,
    calibrated_fft_peak_bytes,
    gate_memory_fingerprint,
    harness_measurement_fingerprint,
    parse_cpu_engine_peak_windows,
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_arm(path: Path, arm: str, dirty: bool) -> tuple[dict, dict]:
    info = dict(line.split("=", 1) for line in (path / f"{arm}.info").read_text().splitlines())
    commit = info["pencil.commit"]
    require(info["build.profile"] == "release" and info["pencil.dirty"] == str(dirty).lower(),
            f"{arm}: expected a release observation with dirty={dirty}")
    cells = {}
    for file in sorted((path / arm).glob("*/gates.json")):
        grid = json.loads(file.read_text())
        require(grid["library_commit"] == commit and grid["library_dirty"] is dirty,
                f"{file}: gate or binary identity differs")
        require(cells.keys().isdisjoint(grid["cells"]), f"{file}: duplicate cell")
        cells.update(grid["cells"])
    require(bool(cells), f"{arm}: no recorded gate cells")
    return info, cells


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory with clean and instrumented release gates")
    parser.add_argument("observations", type=Path, help="verified per-rank ownership TSV from the same run")
    parser.add_argument("--harness", type=Path, required=True, help="exact clean harness checkout used for both arms")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--hostname", required=True)
    args = parser.parse_args()
    harness = args.harness.resolve(strict=True)
    git = ["git", "-C", str(harness)]
    require(not subprocess.check_output([*git, "status", "--porcelain"]), "dirty calibration harness")
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    suite = harness / "benchmarks/suites/pencil-distributed.yaml"
    build = None
    commits = []
    all_cells = []
    for arm in ("t0", "candidate"):
        info, clean = read_arm(args.run / "clean", arm, False)
        probed_info, probed = read_arm(args.run / "instrumented", arm, True)
        require(clean.keys() == probed.keys(), f"{arm}: probe changed the cell grid")
        require(all(gate_memory_fingerprint(m) == gate_memory_fingerprint(probed[key])
                    for key, m in clean.items()), f"{arm}: probe changed the raw gate metrics")
        require({k: v for k, v in info.items() if k != "pencil.dirty"}
                == {k: v for k, v in probed_info.items() if k != "pencil.dirty"},
                f"{arm}: probe changed the runtime or build identity")
        common = {k: info[k.replace("_", ".", 1)] for k in E0_FFT_BUILD_FIELDS}
        require(build is None or common == build, "baseline and candidate have different build identities")
        build = common
        commits.append(info["pencil.commit"])
        all_cells.append(clean)
    t0, candidate = all_cells
    require(commits[0] != commits[1], "both observations measured the same revision")
    observations = {}
    with args.observations.open(newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            name = (row["cell"], int(row["window"]), int(row["rank"]))
            require(name not in observations, f"{name}: duplicate FFT ownership observation")
            observations[name] = row
    cells = {}
    for key, current in sorted(candidate.items()):
        parts = key.split("/")
        if parts[1] not in CPU_ENGINE_PEAK_FAMILIES:
            continue
        old = t0[key]
        base_peak = old["max_rank_peak_live_bytes"]
        windows = parse_cpu_engine_peak_windows(
            key, current["cpu_engine_peak_windows"], int(parts[-1]), parts[1], False,
            is_t0_commit=False, raw_peak_bytes=current["max_rank_peak_live_bytes"],
        )
        require(windows is not None, f"{key}: no live FFT setup measurements")
        owners = []
        for w, window in enumerate(windows):
            owners.append([])
            for rank, live in enumerate(window):
                row = observations.pop((key, w, rank))
                expected = (live["before_plan_ready_peak_bytes"], live["fftw_install_retained_bytes"],
                            live["constructor_retained_bytes"],
                            max(live["constructor_peak_bytes"], live["after_constructor_peak_bytes"]))
                observed = tuple(int(row[k]) for k in ("pre_ready_peak", "candidate_provider", "engine", "candidate_raw"))
                require(expected == observed and int(row["t0_raw"]) <= base_peak,
                        f"{key}: probe differs from gate at window {w}, rank {rank}")
                owner = [int(row["t0_fft_heap"]) + int(row["t0_fft_inline"]),
                         int(row["candidate_fft_heap"]) + int(row["candidate_fft_inline"]), observed[1]]
                computed = calibrated_fft_peak_bytes(key, [[live]], [[owner]], base_peak)
                require(computed == int(row["hypothetical_peak"]), f"{key}: inconsistent peak calculation")
                owners[w].append(owner)
        cells[key] = {"t0": gate_memory_fingerprint(old), "candidate": gate_memory_fingerprint(current), "windows": owners}
    require(bool(cells) and not observations, "incomplete or overbroad E0 FFT ownership observations")
    data = {
        "identity": {
            "t0_commit": commits[0], "candidate_commit": commits[1], "target_profile": args.profile,
            "hostname": args.hostname, "suite_sha256": hashlib.sha256(suite.read_bytes()).hexdigest(), "build": build,
        },
        "harness_measurement_sha256": harness_measurement_fingerprint(harness, revision),
    }
    print(json.dumps(data, sort_keys=True, indent=2).removesuffix("\n}") + ',\n  "cells": {')
    print(",\n".join(f"    {json.dumps(key)}: {json.dumps(entry, sort_keys=True)}" for key, entry in cells.items()))
    print("  }\n}")


if __name__ == "__main__":
    main()
