#!/usr/bin/env python3
"""Gate-enforcing wrapper around `campaign_toolkit.publish_report`.

Accepts a single recorded run directory (matching `campaign_toolkit.publish_report`), and
refuses to publish unless `<run-dir>/gates.json`, `<run-dir>/binary-info.txt`,
`<run-dir>/pbench-launch`, `<run-dir>/Cargo.lock.resolved`, and `scripts/check_t0_gates.py`
pass against `T0` (or `T0` self-check when `<run-dir>` is at `T0`).
"""
from __future__ import annotations

import argparse
import importlib.util
import pathlib
import sys

import yaml
from campaign_toolkit.publish_report import main as toolkit_publish_main


def load_gate_checker(root: pathlib.Path):
    spec = importlib.util.spec_from_file_location(
        "check_t0_gates", root / "scripts" / "check_t0_gates.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_publish_run_dir(argv: list[str]) -> pathlib.Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="recorded run directory to validate and publish")
    parsed = parser.parse_args(argv)
    return pathlib.Path(parsed.run_dir)


def enforce_t0_gates(root: pathlib.Path, argv: list[str]) -> int:
    try:
        run_dir = parse_publish_run_dir(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1

    if not run_dir.is_dir():
        print(f"ERROR: expected run directory, got {run_dir}", file=sys.stderr)
        return 1
    manifest_path = run_dir / "run.yaml"
    if not manifest_path.is_file():
        print(f"ERROR: missing {manifest_path}", file=sys.stderr)
        return 1

    checker = load_gate_checker(root)
    gates_yaml = root / "benchmarks" / "t0-gates.yaml"
    cfg = yaml.safe_load(gates_yaml.read_text(encoding="utf-8"))
    t0_sha = str(cfg["baseline_commit"])

    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    lib_commit = (manifest.get("library") or {}).get("commit")
    if lib_commit == t0_sha:
        base_dir = run_dir
    else:
        base_dir = checker.find_t0_baseline_run(
            root, str(manifest.get("target_profile")), str(manifest.get("suite_id")), t0_sha
        )
        if base_dir is None:
            print(
                f"ERROR: cannot publish non-T0 run {run_dir} before a T0 ({t0_sha[:12]}) "
                f"baseline is recorded for ({manifest.get('target_profile')}, {manifest.get('suite_id')})",
                file=sys.stderr,
            )
            return 1
    waivers: list[str] = []
    waiver_file = run_dir / "gate_waivers.yaml"
    if waiver_file.is_file():
        wdata = yaml.safe_load(waiver_file.read_text(encoding="utf-8")) or {}
        waivers.extend(str(x) for x in (wdata.get("allow_newly_skipped") or []))

    code, lines = checker.evaluate(
        gates_yaml,
        base_dir,
        run_dir,
        base_dir / "gates.json",
        run_dir / "gates.json",
        allow_newly_skipped=waivers,
        repo_root=root,
    )
    if code != 0:
        print(f"ERROR: T0 gate check rejected publication of {run_dir}:", file=sys.stderr)
        for line in lines:
            print(f"  {line}", file=sys.stderr)
        return code
    return 0


def main(argv: list[str] | None = None) -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    args = list(sys.argv[1:] if argv is None else argv)
    gate_rc = enforce_t0_gates(root, args)
    if gate_rc != 0:
        return gate_rc
    return int(toolkit_publish_main(args, root=root) or 0)


if __name__ == "__main__":
    sys.exit(main())
