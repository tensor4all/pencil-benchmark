#!/usr/bin/env python3
"""Gate-enforcing wrapper around `campaign_toolkit.record_run`.

Always passes `--no-publish` to `campaign_toolkit.record_run` so raw runs never bypass `T0` gates.
When `--no-publish` was not requested by the caller, automatically records `<run-dir>/gates.json`
and invokes `scripts/publish_report.py` (which enforces `scripts/check_t0_gates.py` before
publishing) followed by `scripts/gen_index.py --write`.
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

import yaml
from campaign_toolkit.record_run import main as toolkit_record_main


def existing_run_dirs(root: pathlib.Path) -> set[pathlib.Path]:
    data_dir = root / "data" / "results"
    if not data_dir.is_dir():
        return set()
    return {p.parent.resolve() for p in data_dir.rglob("run.yaml")}


def main(argv: list[str] | None = None) -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    raw_args = list(sys.argv[1:] if argv is None else argv)
    caller_no_publish = "--no-publish" in raw_args
    record_args = raw_args if caller_no_publish else [*raw_args, "--no-publish"]

    before = existing_run_dirs(root)
    rc = int(toolkit_record_main(record_args, root=root) or 0)
    if rc != 0 or caller_no_publish:
        return rc

    after = existing_run_dirs(root)
    created = sorted(after - before)
    if len(created) != 1:
        print(
            f"ERROR: expected 1 new run directory after recording, observed {len(created)}",
            file=sys.stderr,
        )
        return 1

    run_dir = created[0]
    manifest = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))
    suite_id = str(manifest["suite_id"])
    binary_path = str((manifest.get("binary") or {}).get("path") or "")
    if not binary_path:
        print(f"ERROR: recorded {run_dir}/run.yaml lacks binary.path", file=sys.stderr)
        return 1

    gates_cmd = [
        sys.executable,
        str(root / "scripts" / "record_gates.py"),
        suite_id,
        "--binary",
        binary_path,
        "--run-dir",
        str(run_dir),
    ]
    gr = subprocess.run(gates_cmd)
    if gr.returncode != 0:
        return gr.returncode

    pub_cmd = [sys.executable, str(root / "scripts" / "publish_report.py"), str(run_dir)]
    pr = subprocess.run(pub_cmd)
    if pr.returncode != 0:
        return pr.returncode

    idx_cmd = [sys.executable, str(root / "scripts" / "gen_index.py"), "--write"]
    return subprocess.run(idx_cmd).returncode


if __name__ == "__main__":
    sys.exit(main())
