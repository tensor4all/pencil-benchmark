#!/usr/bin/env python3
"""Record deterministic `pbench-launch gates` allocation and peak live-byte metrics for a suite.

Usage:
    python scripts/record_gates.py <suite-id> --binary <path-to-pbench-launch> [--run-dir <dir>] [--out <gates.json>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import yaml


def load_suite(root: pathlib.Path, suite_id: str) -> dict:
    path = root / "benchmarks" / "suites" / f"{suite_id}.yaml"
    if not path.is_file():
        sys.exit(f"ERROR: suite file not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def expand_families(suite: dict, group_names: list[str]) -> list[str]:
    groups = suite.get("family_groups") or {}
    out: list[str] = []
    for g in group_names:
        for fam in groups.get(g, []):
            if fam not in out:
                out.append(fam)
    return out


def verify_launcher_elf_and_lock(binary: pathlib.Path) -> tuple[str, str, str]:
    binary_sha256 = hashlib.sha256(binary.read_bytes()).hexdigest()
    elf_path = binary.parent / "pbench"
    lock_path = binary.parent / "Cargo.lock.resolved"
    if not elf_path.is_file():
        sys.exit(f"ERROR: sibling pbench ELF not found next to {binary}")
    if not lock_path.is_file():
        sys.exit(f"ERROR: sibling Cargo.lock.resolved not found next to {binary}")
    elf_sha256 = hashlib.sha256(elf_path.read_bytes()).hexdigest()
    lock_sha256 = hashlib.sha256(lock_path.read_bytes()).hexdigest()
    launcher_text = binary.read_text(encoding="utf-8", errors="replace")
    if f'EXPECTED_ELF_SHA="{elf_sha256}"' not in launcher_text:
        sys.exit(
            f"ERROR: {binary} does not pin sibling pbench ELF sha256={elf_sha256}; "
            "rebuild via scripts/build_for_pencil_rev.sh"
        )
    if f'EXPECTED_LOCK_SHA="{lock_sha256}"' not in launcher_text:
        sys.exit(
            f"ERROR: {binary} does not pin sibling Cargo.lock.resolved sha256={lock_sha256}; "
            "rebuild via scripts/build_for_pencil_rev.sh"
        )
    return binary_sha256, elf_sha256, lock_sha256


def query_binary_identity(
    binary: pathlib.Path, allow_dirty: bool, allow_nonrelease: bool
) -> dict[str, object]:
    proc = subprocess.run(
        [str(binary), "info"],
        check=True,
        capture_output=True,
        text=True,
    )
    kv: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    commit = kv.get("pencil.commit", "")
    dirty_raw = kv.get("pencil.dirty", "")
    profile = kv.get("build.profile", "")
    rustc = kv.get("build.rustc", "")
    mpi_ver = kv.get("mpi.library_version", "")
    mpi_sha = kv.get("mpi.library_sha256", "")
    fftw_raw = kv.get("fftw.available", "")
    fftw_f64 = kv.get("fftw.f64_version", "")
    fftw_f64_sha = kv.get("fftw.f64_sha256", "")
    fftw_f32 = kv.get("fftw.f32_version", "")
    fftw_f32_sha = kv.get("fftw.f32_sha256", "")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        sys.exit(
            f"ERROR: {binary} reported invalid pencil.commit={commit!r}; "
            "build via scripts/build_for_pencil_rev.sh"
        )
    if dirty_raw not in ("true", "false"):
        sys.exit(f"ERROR: {binary} reported invalid pencil.dirty={dirty_raw!r}")
    is_dirty = dirty_raw == "true"
    if is_dirty and not allow_dirty:
        sys.exit(f"ERROR: {binary} was built from a dirty pencil-rs tree ({commit})")
    if profile != "release" and not allow_nonrelease:
        sys.exit(f"ERROR: {binary} reported build.profile={profile!r}; expected 'release'")
    if not rustc or rustc == "unknown":
        sys.exit(f"ERROR: {binary} reported missing build.rustc")
    if not mpi_ver or mpi_ver == "unknown":
        sys.exit(f"ERROR: {binary} reported missing mpi.library_version")
    if not re.fullmatch(r"[0-9a-f]{64}", mpi_sha):
        sys.exit(f"ERROR: {binary} reported invalid mpi.library_sha256={mpi_sha!r}")
    if fftw_raw not in ("true", "false"):
        sys.exit(f"ERROR: {binary} reported invalid fftw.available={fftw_raw!r}")
    fftw_ok = fftw_raw == "true"
    if not fftw_f64 or not fftw_f32:
        sys.exit(
            f"ERROR: {binary} reported empty FFTW version field (f64={fftw_f64!r}, f32={fftw_f32!r})"
        )
    for prec, ver, sha in (("f64", fftw_f64, fftw_f64_sha), ("f32", fftw_f32, fftw_f32_sha)):
        if ver == "unavailable":
            if sha != "unavailable":
                sys.exit(f"ERROR: {binary} reported fftw.{prec}_version=unavailable with sha={sha!r}")
        elif not re.fullmatch(r"[0-9a-f]{64}", sha):
            sys.exit(f"ERROR: {binary} reported invalid fftw.{prec}_sha256={sha!r}")
    both_loaded = fftw_f64 != "unavailable" and fftw_f32 != "unavailable"
    if fftw_ok != both_loaded:
        sys.exit(
            f"ERROR: {binary} reported fftw.available={fftw_ok} inconsistent with per-precision "
            f"versions (f64={fftw_f64!r}, f32={fftw_f32!r})"
        )
    return {
        "library_commit": commit,
        "library_dirty": is_dirty,
        "build_profile": profile,
        "build_rustc": rustc,
        "mpi_library_version": mpi_ver,
        "mpi_library_sha256": mpi_sha,
        "fftw_available": fftw_ok,
        "fftw_f64_version": fftw_f64,
        "fftw_f64_sha256": fftw_f64_sha,
        "fftw_f32_version": fftw_f32,
        "fftw_f32_sha256": fftw_f32_sha,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite_id", help="Suite id (pencil-local or pencil-distributed)")
    parser.add_argument("--binary", required=True, help="Path to built pbench-launch executable")
    parser.add_argument("--run-dir", help="Optional run directory to cross-check and archive launcher into")
    parser.add_argument("--out", help="Destination gates.json path (defaults to <run-dir>/gates.json)")
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow dirty pencil-rs build for local smoke checks",
    )
    parser.add_argument(
        "--allow-nonrelease",
        action="store_true",
        help="Allow non-release build profile for local smoke checks",
    )
    args = parser.parse_args()

    if not args.out and not args.run_dir:
        sys.exit("ERROR: specify --out <path> or --run-dir <dir>")

    root = pathlib.Path(__file__).resolve().parent.parent
    suite = load_suite(root, args.suite_id)
    binary = pathlib.Path(args.binary).resolve()
    if not binary.is_file():
        sys.exit(f"ERROR: binary not found: {binary}")

    binary_sha256, pbench_elf_sha256, resolved_lock_sha256 = verify_launcher_elf_and_lock(binary)
    ident = query_binary_identity(binary, args.allow_dirty, args.allow_nonrelease)
    library_commit = str(ident["library_commit"])

    if args.run_dir:
        run_dir = pathlib.Path(args.run_dir)
        manifest_path = run_dir / "run.yaml"
        if not manifest_path.is_file():
            sys.exit(f"ERROR: missing {manifest_path}")
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("suite_id") != args.suite_id:
            sys.exit(
                f"ERROR: run.yaml suite_id={manifest.get('suite_id')!r} != {args.suite_id!r}"
            )
        if (manifest.get("library") or {}).get("commit") != library_commit:
            sys.exit(
                f"ERROR: binary pencil.commit={library_commit} != run.yaml library.commit={(manifest.get('library') or {}).get('commit')}"
            )
        if (manifest.get("binary") or {}).get("sha256") != binary_sha256:
            sys.exit(
                f"ERROR: binary sha256={binary_sha256} != run.yaml binary.sha256={(manifest.get('binary') or {}).get('sha256')}"
            )
        binfo_path = run_dir / "binary-info.txt"
        if not binfo_path.is_file():
            sys.exit(f"ERROR: missing {binfo_path} from timed run")
        binfo_kv: dict[str, str] = {}
        for line in binfo_path.read_text(encoding="utf-8").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                binfo_kv[k.strip()] = v.strip()
        expected_binfo = {
            "pencil.commit": library_commit,
            "pencil.dirty": "true" if ident["library_dirty"] else "false",
            "build.profile": str(ident["build_profile"]),
            "build.rustc": str(ident["build_rustc"]),
            "mpi.library_version": str(ident["mpi_library_version"]),
            "mpi.library_sha256": str(ident["mpi_library_sha256"]),
            "fftw.available": "true" if ident["fftw_available"] else "false",
            "fftw.f64_version": str(ident["fftw_f64_version"]),
            "fftw.f64_sha256": str(ident["fftw_f64_sha256"]),
            "fftw.f32_version": str(ident["fftw_f32_version"]),
            "fftw.f32_sha256": str(ident["fftw_f32_sha256"]),
        }
        for k, want_v in expected_binfo.items():
            if binfo_kv.get(k) != want_v:
                sys.exit(
                    f"ERROR: runtime drift between timed binary-info.txt ({k}={binfo_kv.get(k)!r}) "
                    f"and current gate binary ({want_v!r})"
                )
        shutil.copyfile(binary, run_dir / "pbench-launch")
        shutil.copyfile(binary.parent / "Cargo.lock.resolved", run_dir / "Cargo.lock.resolved")

    merged_cells: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="pbench-gates-") as tmp:
        tmp_dir = pathlib.Path(tmp)
        idx = 0
        for run_block in suite.get("runs") or []:
            dtypes = ",".join(str(x) for x in run_block["dtypes"])
            engines = ",".join(str(x) for x in run_block["engines"])
            for threads in run_block["threads"]:
                for pop in run_block["populations"]:
                    idx += 1
                    fams = ",".join(expand_families(suite, pop["groups"]))
                    shapes = ",".join(str(x) for x in pop["n"])
                    batches = ",".join(str(x) for x in pop["batch"])
                    part_path = tmp_dir / f"part-{idx}.json"
                    cmd = [
                        str(binary),
                        "gates",
                        "--threads",
                        str(threads),
                        "--regime",
                        str(pop["regime"]),
                        "--family",
                        fams,
                        "--n",
                        shapes,
                        "--batch",
                        batches,
                        "--dtype",
                        dtypes,
                        "--rows",
                        engines,
                        "--out",
                        str(part_path),
                    ]
                    subprocess.run(cmd, check=True)
                    part = json.loads(part_path.read_text(encoding="utf-8"))
                    for cell_key, metrics in (part.get("cells") or {}).items():
                        if cell_key in merged_cells:
                            sys.exit(f"ERROR: duplicate gate cell {cell_key!r}")
                        merged_cells[cell_key] = metrics

    out_path = pathlib.Path(args.out) if args.out else (pathlib.Path(args.run_dir) / "gates.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "suite_id": args.suite_id,
        **ident,
        "binary_sha256": binary_sha256,
        "pbench_elf_sha256": pbench_elf_sha256,
        "resolved_lock_sha256": resolved_lock_sha256,
        "cells": merged_cells,
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"recorded {len(merged_cells)} gate cell(s) for {library_commit[:12]} to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
