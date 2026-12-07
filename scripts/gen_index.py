#!/usr/bin/env python3
"""Lock-serialized wrapper around `campaign_toolkit.gen_index`."""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import os
import pathlib
import sys

from campaign_toolkit.gen_index import main as toolkit_gen_index_main


def _load_publish_report(repo_root: pathlib.Path):
    spec = importlib.util.spec_from_file_location(
        "publish_report", repo_root / "scripts" / "publish_report.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None, root: pathlib.Path | None = None) -> int:
    repo_root = (root or pathlib.Path(__file__).resolve().parent.parent).resolve()
    args = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(
        description="Generate or check the campaign's result index."
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="fail if the committed file differs, or a required cell is missing/stale",
    )
    ap.add_argument(
        "--fail-on-stale",
        action="store_true",
        help="also fail when a required cell is stale",
    )
    ap.add_argument("--write", action="store_true", help="write result/INDEX.md")
    parsed = ap.parse_args(args)
    if parsed.write and (parsed.check or parsed.fail_on_stale):
        ap.error("--write cannot be combined with --check or --fail-on-stale")
    if not parsed.write:
        return int(toolkit_gen_index_main(args, root=repo_root) or 0)

    pub_mod = _load_publish_report(repo_root)
    checker = pub_mod.load_gate_checker(repo_root)
    try:
        pub_lock_fd = pub_mod._acquire_publish_output_lock(repo_root, checker)
    except (ValueError, OSError) as exc:
        print(
            f"ERROR: failed to acquire publication lock in {repo_root}: {exc}",
            file=sys.stderr,
        )
        return 1
    try:
        return pub_mod.write_index_and_history_locked(repo_root, checker)
    finally:
        try:
            fcntl.flock(pub_lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(pub_lock_fd)


if __name__ == "__main__":
    sys.exit(main())
