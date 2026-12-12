#!/usr/bin/env python3
"""Evaluate predeclared `T0` noise, allocation, peak-memory, and runtime gates (`#232`).

Exit codes:
  0: VERDICT: PASS (all noise, comparability, coverage, allocation, peak-live-byte, and runtime gates hold)
  1: VERDICT: FAIL (manifest/provenance/guard/power/suite mismatch, failed process set, coverage loss, or regression)
  2: VERDICT: INCONCLUSIVE (one or more baseline or candidate cells exceeded `max_relative_half_iqr`;
     noisy runs are disqualified wholesale without cherry-picking cells)
  3: VERDICT: ERROR (transient checker execution/host/filesystem error such as ENOSPC in temp CSV staging,
     EIO, EMFILE/ENFILE, or MemoryError; recorded candidate runs must be preserved on disk)
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime
import errno
import fcntl
import hashlib
import io
import itertools
import json
import math
import os
import pathlib
import re
import signal
import stat
import statistics
import subprocess
import sys
import tempfile
import tomllib

import yaml
from campaign_toolkit import descriptor, jsonschema_lite, timing_evidence


class TransientCheckerExecutionError(RuntimeError):
    """Raised when gate evaluation cannot complete due to a transient host, temp-FS, or I/O
    execution error (such as ENOSPC during temporary CSV materialization), rather than an
    evidence or threshold violation."""


_TRANSIENT_HOST_ERRNOS = frozenset(
    e
    for e in (
        getattr(errno, "ENOSPC", None),
        getattr(errno, "EDQUOT", None),
        getattr(errno, "EIO", None),
        getattr(errno, "EMFILE", None),
        getattr(errno, "ENFILE", None),
        getattr(errno, "ENOMEM", None),
        getattr(errno, "ENOBUFS", None),
        getattr(errno, "EROFS", None),
        getattr(errno, "ESTALE", None),
        getattr(errno, "ETIMEDOUT", None),
    )
    if e is not None
)


def _is_transient_checker_error(exc: BaseException) -> bool:
    # Deliberately liberal: a false "transient" only keeps an unpublishable run for a re-check,
    # while a false "gate failure" disqualifies a valid run.
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, (TransientCheckerExecutionError, MemoryError)):
            return True
        if isinstance(cur, OSError) and cur.errno in _TRANSIENT_HOST_ERRNOS:
            return True
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
    return False


_TRANSIENT_STDERR_PHRASES = (
    "too many open files",
    "cannot allocate memory",
    "out of memory",
    "resource temporarily unavailable",
    "no space left on device",
    "disk quota exceeded",
    "input/output error",
    "stale file handle",
    "read-only file system",
    "no buffer space available",
    "connection timed out",
)


def _run_subprocess_checked(cmd: list[str], **kwargs):
    # C locale keeps git's strerror text matchable by _TRANSIENT_STDERR_PHRASES.
    kwargs["env"] = {**(kwargs.get("env") or os.environ), "LC_ALL": "C", "LANG": "C"}
    try:
        proc = subprocess.run(cmd, **kwargs)
    except OSError as exc:
        raise TransientCheckerExecutionError(
            f"failed to execute subprocess {cmd[:3]!r}: {exc}"
        ) from exc
    if proc.returncode < 0:
        raise TransientCheckerExecutionError(
            f"subprocess {cmd[:3]!r} terminated by signal {-proc.returncode}"
        )
    if proc.returncode != 0:
        raw_err = proc.stderr
        err_txt = (
            raw_err
            if isinstance(raw_err, str)
            else (raw_err or b"").decode("utf-8", errors="replace")
        )
        low_err = err_txt.lower()
        # Substring match on purpose (see _is_transient_checker_error): git may report the errno
        # on a warning, "remote:" or loader line.
        if any(phrase in low_err for phrase in _TRANSIENT_STDERR_PHRASES):
            raise TransientCheckerExecutionError(
                f"subprocess {cmd[:3]!r} failed due to transient host resource error: {err_txt.strip()}"
            )
    return proc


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


def set_median_min_sets(noise_cfg: dict, manifest: dict) -> int | None:
    """Minimum process sets when the run's suite uses the set-median rule (pencil-benchmark#2)."""
    return (noise_cfg.get("set_median_suites") or {}).get(manifest.get("suite_id"))


def cell_runtime_ms(sample_lists: list[list[float]], outliers: dict[int, str] | None) -> float:
    """Pooled median, or (set-median suites) the median of the retained set medians."""
    if outliers is not None:
        return statistics.median(
            statistics.median(vals) for i, vals in enumerate(sample_lists) if i not in outliers
        )
    return statistics.median(v for vals in sample_lists for v in vals)


SET_MEDIANS_FILE = "set-medians.json"
# pencil-benchmark#2: a cell with more outlier sets than this (of >= 8) is INCONCLUSIVE.
MAX_OUTLIER_SETS = 2
TIMED_GUARD_RE = re.compile(r"run(\d+)-(.+)-(\d+)t\.guard")


def cell_outliers(
    key: tuple[str, ...], sample_lists: list[list[float]], busy: set[tuple[int, str, str]], max_rel: float
) -> dict[int, str]:
    """Outlier sets of one cell and why: own relative half-IQR > max_rel, or a post-run busy
    retry in that set's timed guard log. Identical for T0 and candidates; no manual exclusion."""
    out: dict[int, str] = {}
    for i, vals in enumerate(sample_lists):
        reasons = []
        r_hiqr = relative_half_iqr(vals)
        if r_hiqr > max_rel:
            reasons.append(f"relative_half_iqr={r_hiqr:.4f}")
        if (i, key[0], key[-1]) in busy:
            reasons.append("post-run busy retry")
        if reasons:
            out[i] = ", ".join(reasons)
    return out


def set_median_modes(sample_lists: list[list[float]], max_rel: float, outliers: dict[int, str]) -> dict:
    """Per-set medians and the fast/slow split of the retained (non-outlier) sets. A set is slow
    when its median exceeds the fastest retained set median by more than max_rel."""
    set_medians = [statistics.median(vals) for vals in sample_lists]
    kept = [m for i, m in enumerate(set_medians) if i not in outliers]
    # All sets outliers: no retained value; check_noise reports the cell through the outlier cap.
    limit = (1.0 + max_rel) * min(kept) if kept else math.inf
    slow = [m for m in kept if m > limit]
    fast = [m for m in kept if m <= limit]
    return {
        "set_medians_ms": [
            {"set": i, "median_ms": m, "outlier": outliers.get(i)} for i, m in enumerate(set_medians)
        ],
        "full_median_ms": statistics.median(set_medians),
        "recorded_ms": statistics.median(kept) if kept else None,
        "outlier_sets": len(outliers),
        "retained_sets": len(kept),
        "slow_sets": len(slow),
        "fast_mode_ms": statistics.median(fast) if fast else None,
        "slow_mode_ms": statistics.median(slow) if slow else None,
    }


def render_set_medians(
    per_cell_sets: dict[tuple[str, ...], list[list[float]]], max_rel: float, busy: set[tuple[int, str, str]]
) -> str:
    cells = {
        canonical_key(k): set_median_modes(v, max_rel, cell_outliers(k, v, busy, max_rel))
        for k, v in per_cell_sets.items()
    }
    doc = {
        "max_relative_half_iqr": max_rel,
        "max_outlier_sets": MAX_OUTLIER_SETS,
        "excluded_sets": sum(c["outlier_sets"] for c in cells.values()),
        "cells": cells,
    }
    return json.dumps(doc, indent=1, sort_keys=True) + "\n"


def _guard_text(label: str, run_dir: pathlib.Path, gname: str, evidence_blobs: dict[str, bytes] | None) -> str:
    if evidence_blobs is not None:
        if gname not in evidence_blobs:
            raise ValueError(f"{label}: missing preloaded guard log {run_dir / gname}")
        raw_gbytes = evidence_blobs[gname]
    else:
        try:
            raw_gbytes = _read_regular_bytes_nofollow(run_dir / gname)
        except OSError as exc:
            raise ValueError(f"{label}: missing or non-regular guard log {run_dir / gname}: {exc}") from exc
    return raw_gbytes.decode("utf-8", errors="replace")


def _is_busy_retry(gtext: str) -> bool:
    return "busy after run" in gtext or "discarding it" in gtext


def busy_retry_sets(
    label: str, run_dir: pathlib.Path, manifest: dict, evidence_blobs: dict[str, bytes] | None = None
) -> set[tuple[int, str, str]]:
    """(set, regime, threads) of every timed run<set>-<regime>-<threads>t.guard with a post-run busy retry."""
    busy: set[tuple[int, str, str]] = set()
    for gname in (manifest.get("guards") or {}).get("logs") or []:
        m = TIMED_GUARD_RE.fullmatch(str(gname))
        if m and _is_busy_retry(_guard_text(label, run_dir, str(gname), evidence_blobs)):
            busy.add((int(m.group(1)), m.group(2), m.group(3)))
    return busy


def write_set_medians(run_dir: pathlib.Path, repo_root: pathlib.Path, gates_yaml: pathlib.Path) -> bool:
    """Write run_dir/set-medians.json for a set-median suite; return whether it applied."""
    cfg = yaml.safe_load(_read_regular_utf8_nofollow(gates_yaml)) or {}
    noise_cfg = cfg.get("noise_disqualification") or {}
    manifest, per_cell_sets, _, _ = load_run_dir(
        "run", run_dir, repo_root, approved_suite_shas=parse_approved_suite_sha256(cfg, gates_yaml)
    )
    if set_median_min_sets(noise_cfg, manifest) is None:
        return False
    busy = busy_retry_sets("run", run_dir, manifest)
    text = render_set_medians(per_cell_sets, float(noise_cfg["max_relative_half_iqr"]), busy)
    (run_dir / SET_MEDIANS_FILE).write_text(text, encoding="utf-8")
    return True


def check_set_medians_file(
    label: str,
    run_dir: pathlib.Path,
    manifest: dict,
    per_cell_sets: dict[tuple[str, ...], list[list[float]]],
    noise_cfg: dict,
    busy: set[tuple[int, str, str]],
) -> list[str]:
    if set_median_min_sets(noise_cfg, manifest) is None:
        return []
    want = render_set_medians(per_cell_sets, float(noise_cfg["max_relative_half_iqr"]), busy)
    try:
        got = _read_regular_bytes_nofollow(run_dir / SET_MEDIANS_FILE).decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        if _is_transient_checker_error(exc):
            raise
        return [f"{label}: missing or unreadable {run_dir / SET_MEDIANS_FILE}: {exc}"]
    if got != want:
        return [f"{label}: {run_dir / SET_MEDIANS_FILE} differs from the set medians of its CSVs"]
    return []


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


def cells_from_suite_dict(suite: dict) -> set[tuple[str, ...]]:
    if not isinstance(suite, dict):
        raise ValueError("suite declaration must be a YAML mapping")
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


def declared_suite_cells(repo_root: pathlib.Path, suite_id: str) -> set[tuple[str, ...]]:
    suite_path = repo_root / "benchmarks" / "suites" / f"{suite_id}.yaml"
    try:
        raw_stxt = _read_regular_utf8_nofollow(suite_path)
    except FileNotFoundError as exc:
        raise ValueError(f"declared suite file not found: {suite_path}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"unreadable or non-regular suite file {suite_path}: {exc}") from exc
    suite = yaml.safe_load(raw_stxt)
    return cells_from_suite_dict(suite)


def resolve_suite_cells_by_sha256(
    label: str,
    run_dir: pathlib.Path,
    repo_root: pathlib.Path,
    suite_id: str,
    expected_sha: str,
    harness_commit: str,
    approved_suite_shas: dict[str, set[str]] | None = None,
    *,
    out_evidence_blobs: dict[str, bytes] | None = None,
) -> set[tuple[str, ...]]:
    if not suite_id or "/" in suite_id or "\\" in suite_id or ".." in suite_id:
        raise ValueError(f"{label}: invalid suite_id {suite_id!r} in run.yaml")
    rel_suite = f"benchmarks/suites/{suite_id}.yaml"
    allowed_shas: set[str] = set((approved_suite_shas or {}).get(suite_id, set()))
    if expected_sha not in allowed_shas:
        raise ValueError(
            f"{label}: run.yaml suite_sha256={expected_sha} is not listed in trusted "
            f"t0-gates.yaml approved_suite_sha256.{suite_id}"
        )

    archived = run_dir / "suite.yaml"
    archived_raw: bytes | None = None
    try:
        archived_raw = _read_regular_bytes_nofollow(archived)
    except FileNotFoundError:
        archived_raw = None
    except OSError as exc:
        raise ValueError(
            f"{label}: unreadable or non-regular archived {archived}: {exc}"
        ) from exc
    if archived_raw is not None:
        archived_sha = hashlib.sha256(archived_raw).hexdigest()
        if archived_sha != expected_sha:
            raise ValueError(
                f"{label}: archived {archived} sha256={archived_sha} != run.yaml suite_sha256={expected_sha}"
            )
        if out_evidence_blobs is not None:
            out_evidence_blobs["suite.yaml"] = archived_raw

    if (repo_root / ".git").exists():
        show_proc = _run_subprocess_checked(
            ["git", "-C", str(repo_root), "show", f"{harness_commit}:{rel_suite}"],
            capture_output=True,
            check=False,
        )
        if show_proc.returncode != 0:
            raise ValueError(
                f"{label}: cannot resolve {rel_suite} at harness.commit={harness_commit} in {repo_root}"
            )
        committed_sha = hashlib.sha256(show_proc.stdout).hexdigest()
        if committed_sha != expected_sha:
            raise ValueError(
                f"{label}: run.yaml suite_sha256={expected_sha} != committed suite sha256={committed_sha} "
                f"at harness.commit={harness_commit}"
            )
        return cells_from_suite_dict(yaml.safe_load(show_proc.stdout.decode("utf-8")))

    if archived_raw is not None:
        return cells_from_suite_dict(yaml.safe_load(archived_raw.decode("utf-8")))
    cur_path = repo_root / rel_suite
    try:
        cur_raw = _read_regular_bytes_nofollow(cur_path)
    except FileNotFoundError as exc:
        raise ValueError(f"{label}: declared suite file not found at {cur_path}") from exc
    except OSError as exc:
        raise ValueError(f"{label}: unreadable or non-regular suite file {cur_path}: {exc}") from exc
    cur_sha = hashlib.sha256(cur_raw).hexdigest()
    if cur_sha != expected_sha:
        raise ValueError(
            f"{label}: run.yaml suite_sha256={expected_sha} != {cur_sha} ({cur_path})"
        )
    return cells_from_suite_dict(yaml.safe_load(cur_raw.decode("utf-8")))


def parse_aware_iso_timestamp(label: str, raw: object) -> datetime.datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{label}: missing ISO-8601 timestamp in run.yaml")
    try:
        dt = datetime.datetime.fromisoformat(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{label}: invalid ISO-8601 timestamp {raw!r}: {exc}") from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{label}: timestamp {raw!r} must include an explicit timezone offset")
    return dt


def parse_cpu_list(label: str, spec: object) -> set[int]:
    if not isinstance(spec, str) or not spec.strip() or spec.strip() == "unpinned":
        raise ValueError(f"{label}: invalid CPU set specification {spec!r}")
    cpus: set[int] = set()
    for token in spec.strip().split(","):
        tok = token.strip()
        if not tok:
            raise ValueError(f"{label}: empty CPU token in {spec!r}")
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            if not lo_s.isdigit() or not hi_s.isdigit():
                raise ValueError(f"{label}: non-numeric CPU range {tok!r} in {spec!r}")
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"{label}: inverted CPU range {tok!r} in {spec!r}")
            cpus.update(range(lo, hi + 1))
        else:
            if not tok.isdigit():
                raise ValueError(f"{label}: non-numeric CPU id {tok!r} in {spec!r}")
            cpus.add(int(tok))
    if not cpus:
        raise ValueError(f"{label}: empty CPU set {spec!r}")
    return cpus


def verify_guard_log_contents(
    label: str,
    gpath: pathlib.Path,
    expected_cset: str,
    *,
    out_evidence_blobs: dict[str, bytes] | None = None,
) -> None:
    try:
        raw_gbytes = _read_regular_bytes_nofollow(gpath)
    except FileNotFoundError as exc:
        raise ValueError(f"{label}: missing guard log file {gpath}") from exc
    except OSError as exc:
        raise ValueError(f"{label}: unreadable or non-regular guard log file {gpath}: {exc}") from exc
    if out_evidence_blobs is not None:
        out_evidence_blobs[gpath.name] = raw_gbytes
    gtext = raw_gbytes.decode("utf-8", errors="replace")
    hdr = re.search(
        r"pinned\.sh:\s+cpus=(\S+)\s+idle_window=(\S+)s\s+max_busy=(\S+)", gtext
    )
    if not hdr:
        raise ValueError(
            f"{label}: guard log {gpath.name} missing pinned.sh parameter header (cpus/idle_window/max_busy)"
        )
    got_cset = hdr.group(1)
    try:
        got_win = float(hdr.group(2))
        got_busy = float(hdr.group(3))
    except ValueError as exc:
        raise ValueError(
            f"{label}: guard log {gpath.name} has non-numeric idle_window/max_busy in header"
        ) from exc
    if not math.isfinite(got_win) or not math.isfinite(got_busy):
        raise ValueError(f"{label}: guard log {gpath.name} has non-finite idle_window/max_busy")
    if got_cset != expected_cset:
        raise ValueError(
            f"{label}: guard log {gpath.name} recorded cpus={got_cset!r}, expected {expected_cset!r}"
        )
    if got_win < 3.0 - 1e-12:
        raise ValueError(
            f"{label}: guard log {gpath.name} recorded idle_window={hdr.group(2)}s < 3s"
        )
    if got_busy < 0.0 or got_busy > 0.05 + 1e-12:
        raise ValueError(
            f"{label}: guard log {gpath.name} recorded max_busy={hdr.group(3)} > 0.05"
        )
    if f"pinned.sh: cpus {expected_cset} idle before and after" not in gtext:
        raise ValueError(
            f"{label}: guard log {gpath.name} lacks 'pinned.sh: cpus {expected_cset} idle before and after' witness"
        )


def cset_for_guard_name(label: str, gname: str, cpu_sets: dict[str, str]) -> str:
    m = re.search(r"-(\d+)t\.guard$", gname)
    if not m or m.group(1) not in cpu_sets:
        raise ValueError(
            f"{label}: cannot map guard log {gname!r} to declared threads.cpu_sets {cpu_sets!r}"
        )
    return cpu_sets[m.group(1)]


def parse_finite_float(source: pathlib.Path, key: str, raw: object, *, min_val: float, strict_gt: bool = False) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{source}: {key}={raw!r} must be a finite number")
    val = float(raw)
    if not math.isfinite(val) or (val <= min_val if strict_gt else val < min_val):
        op = ">" if strict_gt else ">="
        raise ValueError(f"{source}: {key}={raw!r} must be finite and {op} {min_val}")
    return val


def parse_cfg_nonneg_int(source: pathlib.Path, key: str, raw: object, *, min_val: int = 0) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < min_val:
        raise ValueError(f"{source}: {key}={raw!r} must be an integer >= {min_val}")
    return int(raw)


def parse_cfg_str_list(source: pathlib.Path, key: str, raw: object) -> list[str]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, list) or any(
        not isinstance(x, str) or not x.strip() for x in raw
    ):
        raise ValueError(f"{source}: {key}={raw!r} must be a list of non-empty strings")
    return [str(x) for x in raw]


def validate_csv_filename_and_affinity(
    label: str,
    run_dir: pathlib.Path,
    csv_name: str,
    kind_prefix: str,
    cpu_sets: dict[str, str],
    *,
    out_evidence_blobs: dict[str, bytes] | None = None,
) -> tuple[str, str]:
    pat = rf"^{kind_prefix}-(.+)-(\d+)t\.csv$"
    m = re.fullmatch(pat, csv_name)
    if not m:
        raise ValueError(f"{label}: CSV filename {csv_name!r} does not match {pat}")
    want_regime, want_thr = m.group(1), m.group(2)
    if want_thr not in cpu_sets:
        raise ValueError(
            f"{label}: CSV {csv_name!r} thread count {want_thr!r} not in threads.cpu_sets {cpu_sets!r}"
        )
    aff_name = f"{csv_name}.affinity"
    aff_path = run_dir / aff_name
    try:
        raw_aff_bytes = _read_regular_bytes_nofollow(aff_path)
    except FileNotFoundError as exc:
        raise ValueError(f"{label}: missing affinity sidecar {aff_path}") from exc
    except OSError as exc:
        raise ValueError(
            f"{label}: unreadable or non-regular affinity sidecar {aff_path}: {exc}"
        ) from exc
    if out_evidence_blobs is not None:
        out_evidence_blobs[aff_name] = raw_aff_bytes
    obs_cpus = None
    for line in raw_aff_bytes.decode("utf-8", errors="replace").splitlines():
        if line.startswith("observed_cpus:"):
            obs_cpus = line.split(":", 1)[1].strip()
            break
    if obs_cpus is None:
        raise ValueError(f"{label}: affinity sidecar {aff_path} missing observed_cpus")
    if parse_cpu_list(f"{label} {aff_path.name}", obs_cpus) != parse_cpu_list(
        f"{label} threads.cpu_sets[{want_thr}]", cpu_sets[want_thr]
    ):
        raise ValueError(
            f"{label}: {aff_path.name} observed_cpus={obs_cpus!r} != declared {cpu_sets[want_thr]!r}"
        )
    return want_regime, want_thr


def resolve_git_branch_or_commit_ref(repo_root: pathlib.Path, raw_ref: str) -> str:
    ref = raw_ref.strip()
    if not ref:
        raise ValueError("empty git ref")
    if ref.startswith("refs/tags/"):
        raise ValueError(f"git tag ref {ref!r} is not permitted where a branch or commit is required")
    if ref in ALLOWED_MAIN_REF_NAMES:
        return resolve_trusted_main_ref(repo_root, ref)
    if re.fullmatch(r"[0-9a-f]{40}", ref):
        proc = _run_subprocess_checked(
            ["git", "-C", str(repo_root), "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
            capture_output=True,
            text=True,
            check=False,
        )
        resolved = proc.stdout.strip()
        if proc.returncode != 0 or resolved != ref:
            raise ValueError(f"cannot resolve 40-hex git commit {ref!r} in {repo_root}")
        return resolved
    if ref == "HEAD":
        proc = _run_subprocess_checked(
            ["git", "-C", str(repo_root), "rev-parse", "--verify", "--quiet", "HEAD^{commit}"],
            capture_output=True,
            text=True,
            check=False,
        )
        resolved = proc.stdout.strip()
        if proc.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}", resolved):
            raise ValueError(f"cannot resolve HEAD commit in {repo_root}")
        return resolved
    local_bname: str | None = None
    if ref.startswith("refs/remotes/"):
        fq_ref = ref
    elif ref.startswith("origin/"):
        fq_ref = f"refs/remotes/{ref}"
    elif ref.startswith("refs/heads/"):
        fq_ref = ref
        local_bname = ref[len("refs/heads/") :]
    else:
        fq_ref = f"refs/heads/{ref}"
        local_bname = ref
    sproc = _run_subprocess_checked(
        ["git", "-C", str(repo_root), "show-ref", "--verify", "-s", fq_ref],
        capture_output=True,
        text=True,
        check=False,
    )
    sha = sproc.stdout.strip()
    if sproc.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError(f"cannot resolve git branch ref {ref!r} ({fq_ref}) in {repo_root}")
    cproc = _run_subprocess_checked(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", "--quiet", f"{sha}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    csha = cproc.stdout.strip()
    if cproc.returncode != 0 or csha != sha:
        raise ValueError(f"git branch ref {fq_ref} ({sha}) does not point to a commit in {repo_root}")
    if local_bname is not None:
        rproc = _run_subprocess_checked(
            [
                "git",
                "-C",
                str(repo_root),
                "show-ref",
                "--verify",
                "-s",
                f"refs/remotes/origin/{local_bname}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        rem_sha = rproc.stdout.strip()
        if rproc.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", rem_sha) and rem_sha != csha:
            raise ValueError(
                f"local branch ref {ref!r} ({csha[:12]}) differs from canonical "
                f"refs/remotes/origin/{local_bname} ({rem_sha[:12]}) in {repo_root}"
            )
    return csha


def load_gates_config_dict(
    gates_yaml: pathlib.Path,
    repo_root: pathlib.Path,
    *,
    trusted_gates_ref: str | None = None,
) -> tuple[dict, pathlib.Path]:
    if trusted_gates_ref is not None:
        ref = trusted_gates_ref.strip()
        if not ref:
            raise ValueError("empty --trusted-gates-ref")
        ref_sha = resolve_git_branch_or_commit_ref(repo_root, ref)
        proc = _run_subprocess_checked(
            ["git", "-C", str(repo_root), "show", f"{ref_sha}:benchmarks/t0-gates.yaml"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise ValueError(
                f"cannot load trusted benchmarks/t0-gates.yaml from git ref {ref!r} ({ref_sha[:12]}) in {repo_root}: "
                f"{proc.stderr.strip()}"
            )
        cfg = yaml.safe_load(proc.stdout)
        pseudo_src = pathlib.Path(f"{ref_sha}:benchmarks/t0-gates.yaml")
        if not isinstance(cfg, dict):
            raise ValueError(f"{pseudo_src}: expected YAML mapping")
        return cfg, pseudo_src
    reject_symlinks_along_path(gates_yaml)
    gates_yaml = gates_yaml.resolve()
    try:
        raw_g_txt = _read_regular_utf8_nofollow(gates_yaml)
    except FileNotFoundError as exc:
        raise ValueError(f"missing gates YAML: {gates_yaml}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"unreadable or non-regular gates YAML {gates_yaml}: {exc}") from exc
    cfg = yaml.safe_load(raw_g_txt)
    if not isinstance(cfg, dict):
        raise ValueError(f"{gates_yaml}: expected YAML mapping")
    return cfg, gates_yaml


def parse_approved_suite_sha256(cfg: dict, source: pathlib.Path) -> dict[str, set[str]]:
    raw = cfg.get("approved_suite_sha256")
    if not isinstance(raw, dict) or not raw:
        raise ValueError(
            f"{source}: approved_suite_sha256={raw!r} must be a non-empty mapping of {{suite_id: [64-hex, ...]}}"
        )
    out: dict[str, set[str]] = {}
    for sid, items in raw.items():
        if not isinstance(sid, str) or not sid or "/" in sid or "\\" in sid or ".." in sid:
            raise ValueError(f"{source}: invalid suite_id {sid!r} in approved_suite_sha256")
        vals = parse_cfg_str_list(source, f"approved_suite_sha256.{sid}", items)
        if not vals:
            raise ValueError(
                f"{source}: approved_suite_sha256.{sid} must list at least one 64-hex digest"
            )
        for digest in vals:
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(
                    f"{source}: approved_suite_sha256.{sid} contains non-64-hex digest {digest!r}"
                )
        out[sid] = set(vals)
    return out


VALID_T0_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def is_valid_t0_run_dir_name(name: object) -> bool:
    return (
        isinstance(name, str)
        and bool(name)
        and name not in (".", "..")
        and pathlib.Path(name).name == name
        and bool(VALID_T0_RUN_NAME_RE.fullmatch(name))
    )


def parse_active_t0_baselines(
    cfg: dict, source: pathlib.Path
) -> dict[tuple[str, str], tuple[str, str]]:
    if "active_t0_baselines" not in cfg:
        raise ValueError(f"{source}: missing required active_t0_baselines mapping")
    raw = cfg.get("active_t0_baselines")
    if not isinstance(raw, dict):
        raise ValueError(
            f"{source}: active_t0_baselines={raw!r} must be a mapping of "
            "{profile: {suite_id: {run: <dir>, evidence_sha256: <64-hex>}}}"
        )
    out: dict[tuple[str, str], tuple[str, str]] = {}
    for prof, suites_map in raw.items():
        if not isinstance(prof, str) or not prof or "/" in prof or "\\" in prof or ".." in prof:
            raise ValueError(f"{source}: invalid profile {prof!r} in active_t0_baselines")
        if not isinstance(suites_map, dict) or not suites_map:
            raise ValueError(
                f"{source}: active_t0_baselines.{prof} must be a non-empty suite mapping"
            )
        for sid, entry in suites_map.items():
            if not isinstance(sid, str) or not sid or "/" in sid or "\\" in sid or ".." in sid:
                raise ValueError(
                    f"{source}: invalid suite_id {sid!r} in active_t0_baselines.{prof}"
                )
            if not isinstance(entry, dict):
                raise ValueError(
                    f"{source}: active_t0_baselines.{prof}.{sid}={entry!r} must be a mapping"
                )
            run_name = entry.get("run")
            ev_sha = entry.get("evidence_sha256")
            if not is_valid_t0_run_dir_name(run_name):
                raise ValueError(
                    f"{source}: active_t0_baselines.{prof}.{sid}.run={run_name!r} must match ^[A-Za-z0-9._-]+$"
                )
            if not isinstance(ev_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", ev_sha):
                raise ValueError(
                    f"{source}: active_t0_baselines.{prof}.{sid}.evidence_sha256={ev_sha!r} must be 64-hex"
                )
            assert isinstance(run_name, str)
            out[(prof, sid)] = (run_name, ev_sha)
    return out


def parse_distributed_inplace_indep_policy(
    thresh: dict,
    source: pathlib.Path,
    *,
    baseline_commit: str | None = None,
) -> dict[str, list[dict[str, str]]]:
    key = "distributed_inplace_independent_inv_first"
    if key not in thresh:
        return {}
    raw = thresh.get(key)
    if not isinstance(raw, dict):
        raise ValueError(
            f"{source}: thresholds.{key}={raw!r} must be a mapping of "
            "{family: {exempt_historical_runs: [{run: '<profile>/<suite>/<run>', "
            "library_commit: '<40-hex>', gates_sha256: '<64-hex>'}, ...]}}"
        )
    out: dict[str, list[dict[str, str]]] = {}
    for fam, spec in raw.items():
        if not isinstance(fam, str) or not fam.strip() or "_inplace_" not in fam:
            raise ValueError(
                f"{source}: thresholds.{key} key {fam!r} must be a distributed *_inplace_* family name"
            )
        if not isinstance(spec, dict):
            raise ValueError(
                f"{source}: thresholds.{key}.{fam}={spec!r} must be a mapping"
            )
        unknown = sorted(set(spec) - {"exempt_historical_runs"})
        if unknown:
            raise ValueError(
                f"{source}: thresholds.{key}.{fam} has unknown key(s) {unknown}"
            )
        exempt_raw = spec.get("exempt_historical_runs", [])
        if isinstance(exempt_raw, (str, bytes)) or not isinstance(exempt_raw, list):
            raise ValueError(
                f"{source}: thresholds.{key}.{fam}.exempt_historical_runs must be a list of mappings"
            )
        seen_runs: set[str] = set()
        entries: list[dict[str, str]] = []
        for idx, item in enumerate(exempt_raw):
            eprefix = f"{source}: thresholds.{key}.{fam}.exempt_historical_runs[{idx}]"
            if not isinstance(item, dict):
                raise ValueError(f"{eprefix}={item!r} must be a mapping")
            item_unknown = sorted(set(item) - {"run", "library_commit", "gates_sha256"})
            if item_unknown:
                raise ValueError(f"{eprefix} has unknown key(s) {item_unknown}")
            run_rel = item.get("run")
            if not isinstance(run_rel, str) or "\\" in run_rel or len(run_rel.split("/")) != 3:
                raise ValueError(
                    f"{eprefix}.run={run_rel!r} must have form '<profile>/<suite>/<run_name>'"
                )
            r_prof, r_sid, r_name = run_rel.split("/")
            if (
                not r_prof
                or r_prof in (".", "..")
                or not r_sid
                or r_sid in (".", "..")
                or not is_valid_t0_run_dir_name(r_name)
            ):
                raise ValueError(
                    f"{eprefix}.run={run_rel!r} contains invalid profile, suite_id, or run directory name"
                )
            if run_rel in seen_runs:
                raise ValueError(f"{eprefix}.run={run_rel!r} is duplicated under {fam}")
            seen_runs.add(run_rel)
            lib_cm = item.get("library_commit")
            if not isinstance(lib_cm, str) or not re.fullmatch(r"[0-9a-f]{40}", lib_cm):
                raise ValueError(f"{eprefix}.library_commit={lib_cm!r} must be 40-hex")
            if baseline_commit is not None and lib_cm == baseline_commit:
                raise ValueError(
                    f"{eprefix}.library_commit must not list baseline_commit {lib_cm}"
                )
            g_sha = item.get("gates_sha256")
            if not isinstance(g_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", g_sha):
                raise ValueError(f"{eprefix}.gates_sha256={g_sha!r} must be 64-hex")
            entries.append(
                {"run": run_rel, "library_commit": lib_cm, "gates_sha256": g_sha}
            )
        out[fam] = entries
    return out


def verify_committed_exempt_historical_run(
    repo_root: pathlib.Path,
    entry: dict[str, str],
    *,
    committed_ref: str,
) -> None:
    run_rel = entry["run"]
    want_commit = entry["library_commit"]
    want_gates_sha = entry["gates_sha256"]
    rel_dir = f"data/results/{run_rel}"
    show_manifest = _run_subprocess_checked(
        ["git", "-C", str(repo_root), "show", f"{committed_ref}:{rel_dir}/run.yaml"],
        capture_output=True,
        check=False,
    )
    show_gates = _run_subprocess_checked(
        ["git", "-C", str(repo_root), "show", f"{committed_ref}:{rel_dir}/gates.json"],
        capture_output=True,
        check=False,
    )
    if show_manifest.returncode != 0 or show_gates.returncode != 0:
        raise ValueError(
            f"exempt_historical_runs entry {run_rel!r} does not exist in committed git tree "
            f"at {committed_ref[:12]} (only already-committed historical pre-migration runs may be exempted)"
        )
    committed_gates_sha = hashlib.sha256(show_gates.stdout).hexdigest()
    if committed_gates_sha != want_gates_sha:
        raise ValueError(
            f"exempt_historical_runs entry {run_rel!r} gates_sha256={want_gates_sha} "
            f"!= committed {committed_ref[:12]}:{rel_dir}/gates.json ({committed_gates_sha})"
        )
    committed_manifest = yaml.safe_load(show_manifest.stdout.decode("utf-8"))
    committed_gates = json.loads(show_gates.stdout.decode("utf-8"))
    if not isinstance(committed_manifest, dict) or not isinstance(committed_gates, dict):
        raise ValueError(
            f"exempt_historical_runs entry {run_rel!r} has malformed committed run.yaml or gates.json"
        )
    r_prof, r_sid, _ = run_rel.split("/")
    lib_meta = committed_manifest.get("library") or {}
    if (
        committed_manifest.get("target_profile") != r_prof
        or committed_manifest.get("suite_id") != r_sid
        or lib_meta.get("commit") != want_commit
        or lib_meta.get("dirty") is not False
        or committed_gates.get("library_commit") != want_commit
    ):
        raise ValueError(
            f"exempt_historical_runs entry {run_rel!r} metadata mismatch against committed "
            f"{committed_ref[:12]}:{rel_dir}"
        )
    diff_proc = _run_subprocess_checked(
        ["git", "-C", str(repo_root), "diff", "--quiet", "--no-renames", committed_ref, "--", rel_dir],
        capture_output=True,
        check=False,
    )
    untracked_proc = _run_subprocess_checked(
        [
            "git",
            "-C",
            str(repo_root),
            "ls-files",
            "--others",
            "--exclude-standard",
            "-z",
            "--",
            rel_dir,
        ],
        capture_output=True,
        check=False,
    )
    if diff_proc.returncode != 0 or untracked_proc.returncode != 0 or bool(untracked_proc.stdout):
        raise ValueError(
            f"exempt_historical_runs entry {run_rel!r} has uncommitted or branch modifications "
            f"relative to {committed_ref[:12]}:{rel_dir}"
        )


def reject_symlinks_along_path(path: pathlib.Path, *, stop_at: pathlib.Path | None = None) -> None:
    cur = pathlib.Path(os.path.abspath(str(path)))
    limit = pathlib.Path(os.path.abspath(str(stop_at))) if stop_at is not None else None
    while True:
        if os.path.islink(cur):
            raise ValueError(f"symbolic link is forbidden in benchmark evidence tree: {cur}")
        if limit is not None and cur == limit:
            break
        parent = cur.parent
        if parent == cur:
            break
        cur = parent


def reject_symlinks_in_subtree(subtree: pathlib.Path, *, stop_at: pathlib.Path | None = None) -> None:
    raw = pathlib.Path(os.path.abspath(str(subtree)))
    if os.path.islink(raw):
        raise ValueError(f"symbolic link is forbidden in benchmark evidence tree: {raw}")
    if not os.path.exists(raw):
        return
    reject_symlinks_along_path(raw, stop_at=stop_at)
    for dirpath, dirnames, filenames in os.walk(raw, followlinks=False):
        dpath = pathlib.Path(dirpath)
        for name in [*dirnames, *filenames]:
            candidate = dpath / name
            if os.path.islink(candidate):
                raise ValueError(
                    f"symbolic link is forbidden in benchmark evidence tree: {candidate}"
                )


def validate_inplace_policy_family_names(
    cfg: dict,
    source: pathlib.Path,
    repo_root: pathlib.Path,
    *,
    trusted_gates_ref: str | None = None,
) -> None:
    thresh = cfg.get("thresholds")
    if not isinstance(thresh, dict):
        return
    policy = parse_distributed_inplace_indep_policy(
        thresh, source, baseline_commit=str(cfg.get("baseline_commit") or "")
    )
    if not policy:
        return
    approved = parse_approved_suite_sha256(cfg, source)
    ref_sha = (
        resolve_git_branch_or_commit_ref(repo_root, trusted_gates_ref)
        if trusted_gates_ref is not None
        else None
    )
    declared_dist_inplace: set[str] = set()
    for sid, allowed_shas in sorted(approved.items()):
        raw_suite_bytes: bytes | None = None
        if ref_sha is not None:
            sproc = _run_subprocess_checked(
                ["git", "-C", str(repo_root), "show", f"{ref_sha}:benchmarks/suites/{sid}.yaml"],
                capture_output=True,
                check=False,
            )
            if sproc.returncode == 0:
                raw_suite_bytes = sproc.stdout
        else:
            spath = repo_root / "benchmarks" / "suites" / f"{sid}.yaml"
            try:
                raw_suite_bytes = _read_regular_bytes_nofollow(spath)
            except FileNotFoundError:
                raw_suite_bytes = None
            except OSError as exc:
                raise ValueError(
                    f"{source}: unreadable or non-regular suite file {spath}: {exc}"
                ) from exc
        if raw_suite_bytes is None:
            continue
        suite_sha = hashlib.sha256(raw_suite_bytes).hexdigest()
        if suite_sha not in allowed_shas:
            raise ValueError(
                f"{source}: benchmarks/suites/{sid}.yaml sha256={suite_sha} is not listed in "
                f"approved_suite_sha256.{sid}"
            )
        sdoc = yaml.safe_load(raw_suite_bytes.decode("utf-8"))
        if isinstance(sdoc, dict):
            for cell in cells_from_suite_dict(sdoc):
                if not cell[0].startswith("local-") and "_inplace_" in cell[1]:
                    declared_dist_inplace.add(cell[1])
    for fam in sorted(policy):
        if fam not in declared_dist_inplace:
            raise ValueError(
                f"{source}: thresholds.distributed_inplace_independent_inv_first contains unknown "
                f"distributed *_inplace_* family {fam!r}; declared distributed inplace families: "
                f"{sorted(declared_dist_inplace)}"
            )


def inplace_families_requiring_independent_inv_first(
    thresh: dict,
    source: pathlib.Path,
    *,
    library_commit: str,
    expected_t0_sha: str,
    repo_root: pathlib.Path | None = None,
    run_dir: pathlib.Path | None = None,
    manifest: dict | None = None,
    gates_path: pathlib.Path | None = None,
    gates_bytes_override: bytes | None = None,
    trusted_gates_ref: str | None = None,
    trusted_main_ref: str | None = None,
) -> set[str]:
    if library_commit == expected_t0_sha:
        return set()
    policy = parse_distributed_inplace_indep_policy(
        thresh, source, baseline_commit=expected_t0_sha
    )
    if not policy:
        return set()

    cand_run_rel: str | None = None
    cand_gates_sha: str | None = None
    if (
        run_dir is not None
        and isinstance(manifest, dict)
        and (gates_path is not None or gates_bytes_override is not None)
    ):
        raw_gbytes: bytes | None = gates_bytes_override
        if raw_gbytes is None and gates_path is not None:
            try:
                raw_gbytes = _read_regular_bytes_nofollow(gates_path)
            except FileNotFoundError:
                raw_gbytes = None
            except OSError as exc:
                raise ValueError(
                    f"unreadable or non-regular gates JSON {gates_path}: {exc}"
                ) from exc
        if raw_gbytes is not None:
            prof = str(manifest.get("target_profile") or "")
            sid = str(manifest.get("suite_id") or "")
            rname = run_dir.resolve().name
            if repo_root is None or run_dir.resolve() == (
                repo_root.resolve() / "data" / "results" / prof / sid / rname
            ).resolve():
                cand_run_rel = f"{prof}/{sid}/{rname}"
                cand_gates_sha = hashlib.sha256(raw_gbytes).hexdigest()

    has_git = repo_root is not None and (repo_root / ".git").exists()
    committed_ref: str | None = None
    if has_git and repo_root is not None:
        if trusted_gates_ref is not None:
            committed_ref = resolve_git_branch_or_commit_ref(repo_root, trusted_gates_ref)
        else:
            committed_ref = resolve_trusted_main_ref(repo_root, trusted_main_ref)

    required: set[str] = set()
    for fam, entries in policy.items():
        matched = next((e for e in entries if e["run"] == cand_run_rel), None)
        if (
            matched is not None
            and matched["library_commit"] == library_commit
            and matched["gates_sha256"] == cand_gates_sha
        ):
            if not has_git or repo_root is None or committed_ref is None:
                raise ValueError(
                    f"exempt_historical_runs entry {cand_run_rel!r} requires a git-backed repository "
                    "with canonical main history to verify committed historical run provenance"
                )
            verify_committed_exempt_historical_run(
                repo_root, matched, committed_ref=committed_ref
            )
            continue
        required.add(fam)
    return required


def is_hex_digest(value: object, width: int) -> bool:
    return isinstance(value, str) and len(value) == width and re.fullmatch(r"[0-9a-f]+", value) is not None


def validate_gates_config(cfg: object, source: pathlib.Path) -> tuple[str, dict, dict]:
    if not isinstance(cfg, dict):
        raise ValueError(f"{source}: expected YAML mapping")
    t0_sha = cfg.get("baseline_commit")
    if not isinstance(t0_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", t0_sha):
        raise ValueError(f"{source}: baseline_commit={t0_sha!r} must be a 40-hex commit SHA")
    noise_cfg = cfg.get("noise_disqualification")
    thresh = cfg.get("thresholds")
    if not isinstance(noise_cfg, dict) or not isinstance(thresh, dict):
        raise ValueError(f"{source}: noise_disqualification and thresholds must be mappings")

    parse_finite_float(
        source,
        "noise_disqualification.max_relative_half_iqr",
        noise_cfg.get("max_relative_half_iqr"),
        min_val=0.0,
        strict_gt=True,
    )
    parse_cfg_nonneg_int(
        source,
        "noise_disqualification.min_samples_per_process",
        noise_cfg.get("min_samples_per_process"),
        min_val=2,
    )
    parse_cfg_nonneg_int(
        source,
        "noise_disqualification.min_process_sets",
        noise_cfg.get("min_process_sets"),
        min_val=2,
    )
    set_median_suites = noise_cfg.get("set_median_suites", {})
    if not isinstance(set_median_suites, dict):
        raise ValueError(f"{source}: noise_disqualification.set_median_suites must be a mapping")
    for suite_id, min_sets in set_median_suites.items():
        # Below 4 sets the quartiles of the set medians are interpolations of the extremes.
        parse_cfg_nonneg_int(
            source, f"noise_disqualification.set_median_suites.{suite_id}", min_sets, min_val=4
        )
    legacy = noise_cfg.get("legacy_two_set_local_t0", {})
    legacy_field = f"{source}: noise_disqualification.legacy_two_set_local_t0"
    if not isinstance(legacy, dict):
        raise ValueError(f"{legacy_field} must map <profile>/pencil-local/<run> to an evidence SHA-256")
    for name, digest in legacy.items():
        parts = name.split("/") if isinstance(name, str) else []
        if (len(parts) != 3 or parts[1] != "pencil-local"
                or not all(is_valid_t0_run_dir_name(part) for part in parts)
                or not is_hex_digest(digest, 64)):
            raise ValueError(f"{legacy_field}: invalid local T0 path or evidence digest at {name!r}")
    if noise_cfg.get("disqualify_on_post_run_busy_retry") is not True:
        raise ValueError(
            f"{source}: noise_disqualification.disqualify_on_post_run_busy_retry must be true"
        )

    parse_cfg_nonneg_int(
        source,
        "thresholds.min_untimed_priming_ms",
        thresh.get("min_untimed_priming_ms"),
        min_val=1,
    )

    parse_finite_float(
        source,
        "thresholds.max_paired_baseline_age_hours",
        thresh.get("max_paired_baseline_age_hours"),
        min_val=0.0,
        strict_gt=True,
    )
    parse_finite_float(
        source,
        "thresholds.max_peak_rust_live_bytes_ratio",
        thresh.get("max_peak_rust_live_bytes_ratio"),
        min_val=1.0,
    )
    parse_finite_float(
        source,
        "thresholds.max_median_runtime_ratio",
        thresh.get("max_median_runtime_ratio"),
        min_val=1.0,
    )
    parse_finite_float(
        source,
        "thresholds.tiny_cell_abs_slack_ms",
        thresh.get("tiny_cell_abs_slack_ms"),
        min_val=0.0,
    )
    if not isinstance(thresh.get("allow_distributed_steady_alloc_increase"), bool):
        raise ValueError(
            f"{source}: thresholds.allow_distributed_steady_alloc_increase must be boolean"
        )
    if not isinstance(thresh.get("exclude_empty_cpu_engine_live_bytes", False), bool):
        raise ValueError(
            f"{source}: thresholds.exclude_empty_cpu_engine_live_bytes must be boolean"
        )
    fft_policy = thresh.get("e0_fft_memory_calibration")
    if fft_policy is not None:
        if (not isinstance(fft_policy, dict) or set(fft_policy) != {"candidate_commit", "sha256"}
                or not is_hex_digest(fft_policy["candidate_commit"], 40)
                or fft_policy["candidate_commit"] == t0_sha or not is_hex_digest(fft_policy["sha256"], 64)
                or not thresh.get("exclude_empty_cpu_engine_live_bytes")):
            raise ValueError(f"{source}: invalid thresholds.e0_fft_memory_calibration")
    for ikey in (
        "max_local_plan_first_allocs",
        "max_local_plan_steady_allocs",
        "max_local_nd_candidate_shape_scaling_allocs",
        "max_distributed_first_call_warmup_allocs",
        "max_distributed_shape_scaling_allocs",
    ):
        parse_cfg_nonneg_int(source, f"thresholds.{ikey}", thresh.get(ikey), min_val=0)
    parse_cfg_str_list(
        source, "thresholds.local_nd_candidate_families", thresh.get("local_nd_candidate_families")
    )
    parse_distributed_inplace_indep_policy(thresh, source, baseline_commit=t0_sha)
    parse_cfg_str_list(source, "thresholds.tiny_edge_regimes", thresh.get("tiny_edge_regimes"))
    parse_approved_suite_sha256(cfg, source)
    parse_active_t0_baselines(cfg, source)
    return t0_sha, noise_cfg, thresh


def validate_turbo_off_power(label: str, power: object) -> None:
    if not isinstance(power, dict) or not power:
        raise ValueError(f"{label}: host.power block missing or empty")
    if power.get("intel_no_turbo") == "0" or power.get("cpufreq_boost") == "1":
        raise ValueError(f"{label}: CPU turbo/boost was enabled during measurement ({power})")
    if power.get("intel_no_turbo") != "1" and power.get("cpufreq_boost") != "0":
        raise ValueError(
            f"{label}: host.power must record an explicit turbo-off witness "
            f"(intel_no_turbo='1' or cpufreq_boost='0'), got {power}"
        )


def load_waiver_patterns(
    run_dir: pathlib.Path | None = None,
    extra_patterns: object = None,
    *,
    out_waiver_bytes: dict[str, bytes | None] | None = None,
) -> list[str]:
    patterns: list[str] = []
    if extra_patterns is not None:
        if isinstance(extra_patterns, (str, bytes)) or not isinstance(extra_patterns, list):
            raise ValueError(
                f"allow_newly_skipped must be a list of regex strings, got {type(extra_patterns).__name__}"
            )
        for idx, item in enumerate(extra_patterns):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(
                    f"allow_newly_skipped[{idx}]={item!r} must be a non-empty regex string"
                )
            patterns.append(item)
    if run_dir is not None:
        waiver_file = run_dir / "gate_waivers.yaml"
        raw_wbytes: bytes | None = None
        raw_wtxt: str | None = None
        try:
            raw_wbytes = _read_regular_bytes_nofollow(waiver_file)
            raw_wtxt = raw_wbytes.decode("utf-8", errors="strict")
        except FileNotFoundError:
            raw_wbytes = None
            raw_wtxt = None
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(f"unreadable or non-regular {waiver_file}: {exc}") from exc
        if out_waiver_bytes is not None:
            out_waiver_bytes["gate_waivers.yaml"] = raw_wbytes
        if raw_wtxt is not None:
            try:
                wdata = yaml.safe_load(raw_wtxt)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"invalid YAML in {waiver_file}: {exc}") from exc
            if wdata is None:
                wdata = {}
            if not isinstance(wdata, dict):
                raise ValueError(f"{waiver_file}: expected YAML mapping")
            unknown = sorted(set(wdata) - {"allow_newly_skipped"})
            if unknown:
                raise ValueError(f"{waiver_file}: unknown key(s) {unknown}")
            raw_list = wdata.get("allow_newly_skipped", [])
            if isinstance(raw_list, (str, bytes)) or not isinstance(raw_list, list):
                raise ValueError(
                    f"{waiver_file}: allow_newly_skipped must be a YAML list of non-empty regex strings"
                )
            for idx, item in enumerate(raw_list):
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(
                        f"{waiver_file}: allow_newly_skipped[{idx}]={item!r} must be a non-empty regex string"
                    )
                patterns.append(item)
    for pat in patterns:
        try:
            re.compile(pat)
        except re.error as exc:
            raise ValueError(f"invalid allow_newly_skipped regex {pat!r}: {exc}") from exc
    return patterns
def declared_minimum_priming_ms(
    repo_root: pathlib.Path,
    *,
    trusted_gates_ref: str | None = None,
    thresh: dict | None = None,
) -> int:
    thresh_min = int((thresh or {}).get("min_untimed_priming_ms", 250))
    camp_doc: object = None
    if trusted_gates_ref is not None:
        ref_sha = resolve_git_branch_or_commit_ref(repo_root, trusted_gates_ref)
        proc = _run_subprocess_checked(
            ["git", "-C", str(repo_root), "show", f"{ref_sha}:benchmarks/campaign.yaml"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            camp_doc = yaml.safe_load(proc.stdout)
    else:
        camp_path = repo_root / "benchmarks" / "campaign.yaml"
        try:
            camp_doc = yaml.safe_load(_read_regular_utf8_nofollow(camp_path))
        except FileNotFoundError:
            camp_doc = None
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(
                f"unreadable or non-regular campaign YAML {camp_path}: {exc}"
            ) from exc
    if isinstance(camp_doc, dict):
        timing = camp_doc.get("timing") or {}
        if isinstance(timing, dict):
            p_raw = timing.get("prime_ms", thresh_min)
            b_raw = (timing.get("baseline") or {}).get("prime_ms", thresh_min) if isinstance(timing.get("baseline"), dict) else thresh_min
            return max(thresh_min, int(p_raw), int(b_raw))
    return thresh_min


def validate_host_guards_and_power(
    label: str,
    run_dir: pathlib.Path,
    manifest: dict,
    min_declared_prime_ms: int,
    *,
    out_evidence_blobs: dict[str, bytes] | None = None,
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
    parse_aware_iso_timestamp(label, manifest.get("timestamp"))
    raw_csets = (manifest.get("threads") or {}).get("cpu_sets") or {}
    cpu_sets = {str(k): str(v) for k, v in raw_csets.items()}
    for gname in expected_guards:
        if pathlib.Path(gname).name != gname:
            raise ValueError(f"{label}: guard log {gname!r} must be a basename")
        verify_guard_log_contents(
            label,
            run_dir / gname,
            cset_for_guard_name(label, gname, cpu_sets),
            out_evidence_blobs=out_evidence_blobs,
        )

    host = manifest.get("host") or {}
    validate_turbo_off_power(f"{label} run.yaml", host.get("power"))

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
    *,
    approved_suite_shas: dict[str, set[str]] | None = None,
    min_prime_ms_override: int | None = None,
    out_evidence_blobs: dict[str, bytes] | None = None,
) -> tuple[
    dict,
    dict[tuple[str, ...], list[list[float]]],
    dict[tuple[str, ...], str],
    dict[tuple[str, ...], tuple[int, int, int, int]],
]:
    manifest_path = run_dir / "run.yaml"
    try:
        manifest_raw_bytes = _read_regular_bytes_nofollow(manifest_path)
        manifest_raw_txt = manifest_raw_bytes.decode("utf-8", errors="strict")
    except FileNotFoundError as exc:
        raise ValueError(f"missing manifest: {manifest_path}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"unreadable or non-regular manifest {manifest_path}: {exc}") from exc
    timed_pol_path = run_dir / "cpu-policies.json"
    try:
        timed_pol_raw_bytes = _read_regular_bytes_nofollow(timed_pol_path)
        timed_pol_raw_bytes.decode("utf-8", errors="strict")
    except FileNotFoundError as exc:
        raise ValueError(f"{label}: missing timed CPU policy witness {timed_pol_path}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"{label}: unreadable or non-regular timed CPU policy witness {timed_pol_path}: {exc}"
        ) from exc
    if out_evidence_blobs is not None:
        out_evidence_blobs["run.yaml"] = manifest_raw_bytes
        out_evidence_blobs["cpu-policies.json"] = timed_pol_raw_bytes
    manifest = yaml.safe_load(manifest_raw_txt)
    run_schema = json.loads(
        (descriptor.schemas_dir() / "benchmark-run.schema.json").read_text(encoding="utf-8")
    )
    jsonschema_lite.validate(manifest, run_schema)
    if manifest.get("timing_policy", {}).get("version") != 2:
        raise ValueError(f"{label}: timing_policy.version must be 2")

    # Pre-read all verification and timed CSVs strictly via O_NOFOLLOW | O_NONBLOCK + S_ISREG
    # ONCE, and validate timing_evidence against a staged temp directory of those exact bytes
    # so toolkit's blocking Path.open() never touches FIFOs/symlinks or divergent file contents.
    csv_raw_texts: dict[str, str] = {}
    try:
        staged_tmp_ctx = tempfile.TemporaryDirectory(prefix="pbench-te-csv-")
    except OSError as exc:
        raise TransientCheckerExecutionError(
            f"failed to allocate temporary CSV staging directory: {exc}"
        ) from exc
    with staged_tmp_ctx as staged_te_tmp:
        staged_te_dir = pathlib.Path(staged_te_tmp)
        for csv_key in ("verification_files", "result_files"):
            for raw_cname in sorted(manifest.get(csv_key) or []):
                cname = str(raw_cname)
                if pathlib.Path(cname).name != cname or cname in ("", ".", ".."):
                    raise ValueError(f"{label}: invalid CSV filename {cname!r} in run.yaml")
                try:
                    cbytes = _read_regular_bytes_nofollow(run_dir / cname)
                    ctxt = cbytes.decode("utf-8", errors="strict")
                except (OSError, UnicodeDecodeError) as exc:
                    raise ValueError(
                        f"{run_dir}/{cname}: unreadable or non-regular CSV: {exc}"
                    ) from exc
                csv_raw_texts[cname] = ctxt
                if out_evidence_blobs is not None:
                    out_evidence_blobs[cname] = cbytes
                try:
                    (staged_te_dir / cname).write_bytes(cbytes)
                except OSError as exc:
                    raise TransientCheckerExecutionError(
                        f"failed to stage temporary CSV {cname} for validation: {exc}"
                    ) from exc
        timing_evidence.validate(manifest, staged_te_dir)

    if manifest.get("failed_cells"):
        raise ValueError(f"{run_dir}: run contains failed_cells={manifest['failed_cells']}")
    if (manifest.get("library") or {}).get("dirty") is not False:
        raise ValueError(f"{label}: library.dirty must be false")
    if (manifest.get("verification") or {}).get("grid"):
        raise ValueError(f"{label}: narrowed verification.grid is not permitted for T0 gates")

    min_prime_ms = (
        min_prime_ms_override
        if min_prime_ms_override is not None
        else declared_minimum_priming_ms(repo_root)
    )
    validate_host_guards_and_power(
        label, run_dir, manifest, min_prime_ms, out_evidence_blobs=out_evidence_blobs
    )

    for ident_key in ("harness", "toolkit"):
        ident_obj = manifest.get(ident_key)
        if not isinstance(ident_obj, dict):
            raise ValueError(f"{label}: run.yaml missing {ident_key} mapping")
        if ident_obj.get("dirty") is not False:
            raise ValueError(
                f"{label}: run.yaml {ident_key}.dirty={ident_obj.get('dirty')!r} must be false"
            )
        ident_sha = ident_obj.get("commit")
        if not isinstance(ident_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", ident_sha):
            raise ValueError(
                f"{label}: run.yaml {ident_key}.commit={ident_sha!r} must be a 40-hex commit SHA"
            )
    harness_commit = str(manifest["harness"]["commit"])

    suite_id = str(manifest.get("suite_id") or "")
    got_suite_sha = manifest.get("suite_sha256")
    if not isinstance(got_suite_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", got_suite_sha):
        raise ValueError(f"{label}: run.yaml missing 64-hex suite_sha256 (got {got_suite_sha!r})")
    declared_cells = resolve_suite_cells_by_sha256(
        label,
        run_dir,
        repo_root,
        suite_id,
        got_suite_sha,
        harness_commit,
        approved_suite_shas,
        out_evidence_blobs=out_evidence_blobs,
    )
    cpu_sets = {
        str(k): str(v) for k, v in ((manifest.get("threads") or {}).get("cpu_sets") or {}).items()
    }

    verified_status: dict[tuple[str, ...], str] = {}
    verified_local_allocs: dict[tuple[str, ...], tuple[int, int, int, int]] = {}
    for vname in sorted(manifest.get("verification_files") or []):
        want_v_reg, want_v_thr = validate_csv_filename_and_affinity(
            label,
            run_dir,
            vname,
            "verify",
            cpu_sets,
            out_evidence_blobs=out_evidence_blobs,
        )
        raw_vcsv = csv_raw_texts[vname]
        with io.StringIO(raw_vcsv, newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("regime") != want_v_reg or row.get("threads") != want_v_thr:
                    raise ValueError(
                        f"{run_dir}/{vname}: row ({row.get('regime')!r}, {row.get('threads')!r}t) "
                        f"does not match filename ({want_v_reg!r}, {want_v_thr!r}t)"
                    )
                if row.get("samples_ms"):
                    raise ValueError(f"{run_dir}/{vname}: verification row must not carry samples_ms")
                base_key = tuple(row.get(k, "") for k in timing_evidence.BASE)
                if base_key in verified_status:
                    raise ValueError(f"{run_dir}: duplicate verification cell {base_key}")
                verified_status[base_key] = row["status"]
                if row["status"] == "ok" and base_key[0].startswith("local-"):
                    raw_va = (row.get("verify_steady_allocs") or "").strip()
                    raw_vb = (row.get("verify_steady_alloc_bytes") or "").strip()
                    raw_iva = (row.get("verify_inv_steady_allocs") or "").strip()
                    raw_ivb = (row.get("verify_inv_steady_alloc_bytes") or "").strip()
                    if not all(re.fullmatch(r"\d+", x) for x in (raw_va, raw_vb, raw_iva, raw_ivb)):
                        raise ValueError(
                            f"{run_dir}/{vname}: local ok cell {base_key} missing integer "
                            "verify_steady_allocs/verify_steady_alloc_bytes/"
                            "verify_inv_steady_allocs/verify_inv_steady_alloc_bytes "
                            f"(got {raw_va!r}, {raw_vb!r}, {raw_iva!r}, {raw_ivb!r})"
                        )
                    va, vb, iva, ivb = int(raw_va), int(raw_vb), int(raw_iva), int(raw_ivb)
                    if (va == 0) != (vb == 0) or (iva == 0) != (ivb == 0):
                        raise ValueError(
                            f"{run_dir}/{vname}: contradictory call/byte counts "
                            f"{base_key}: fwd=({va} calls, {vb} B), inv=({iva} calls, {ivb} B)"
                        )
                    verified_local_allocs[base_key] = (va, vb, iva, ivb)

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

    # Numeric set order, so per_cell_sets[key][i] is run<i> even with 10 or more sets.
    for fname in sorted(manifest["result_files"], key=lambda f: (int(re.match(r"run(\d+)", f).group(1)), f)):
        want_r_reg, want_r_thr = validate_csv_filename_and_affinity(
            label,
            run_dir,
            fname,
            r"run\d+",
            cpu_sets,
            out_evidence_blobs=out_evidence_blobs,
        )
        raw_rcsv = csv_raw_texts[fname]
        with io.StringIO(raw_rcsv, newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("regime") != want_r_reg or row.get("threads") != want_r_thr:
                    raise ValueError(
                        f"{run_dir}/{fname}: row ({row.get('regime')!r}, {row.get('threads')!r}t) "
                        f"does not match filename ({want_r_reg!r}, {want_r_thr!r}t)"
                    )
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

    return manifest, per_cell_sets, cell_status, verified_local_allocs


_F_SETLEASE = getattr(fcntl, "F_SETLEASE", 1024)
_F_SETSIG = getattr(fcntl, "F_SETSIG", 10)


def _is_gate_txn_artifact_name(fname: str) -> bool:
    if not fname or pathlib.Path(fname).name != fname or fname == "run.yaml":
        return False
    return fname in (
        "gates.json",
        "pbench-launch",
        "Cargo.lock.resolved",
        "suite.yaml",
    ) or bool(re.fullmatch(r"gates-[A-Za-z0-9_.-]+\.guard", fname))


def _is_gate_txn_temp_name(tmp_name: str, dest_name: str) -> bool:
    return (
        bool(tmp_name)
        and pathlib.Path(tmp_name).name == tmp_name
        and bool(
            re.fullmatch(rf"\.tmp\.{re.escape(dest_name)}\.[A-Za-z0-9_-]+", tmp_name)
        )
    )


def _is_truncated_gate_wal_record_prefix(tail: str) -> bool:
    if not tail or "\r" in tail or "\t" in tail:
        return False
    parts = tail.split(" ")
    if len(parts) > 4:
        return False
    if not (parts[0].isascii() and parts[0].isdigit()):
        return False
    if (
        len(parts) >= 2
        and parts[1] != ""
        and not (parts[1].isascii() and parts[1].isdigit())
    ):
        return False
    if len(parts) >= 3 and parts[1] == "":
        return False
    fixed_arts = (
        "gates.json",
        "pbench-launch",
        "Cargo.lock.resolved",
        "suite.yaml",
    )
    if len(parts) == 3:
        p2 = parts[2]
        if p2 == "":
            return True
        if len(p2) <= 5:
            return ".tmp.".startswith(p2)
        if not p2.startswith(".tmp."):
            return False
        rest = p2[5:]
        if any(
            (fa + ".").startswith(rest)
            or (
                rest.startswith(fa + ".")
                and all(
                    ch.isascii() and (ch.isalnum() or ch in "_-")
                    for ch in rest[len(fa) + 1 :]
                )
            )
            for fa in fixed_arts
        ):
            return True
        if "gates-".startswith(rest):
            return True
        if rest.startswith("gates-") and all(
            ch.isascii() and (ch.isalnum() or ch in "_.-") for ch in rest[6:]
        ):
            return True
        return False
    if len(parts) == 4:
        p2 = parts[2]
        if not p2.startswith(".tmp.") or len(p2) <= 5:
            return False
        full_dest, dot, _ = p2[5:].rpartition(".")
        if not dot or not _is_gate_txn_artifact_name(full_dest):
            return False
        if not _is_gate_txn_temp_name(p2, full_dest):
            return False
        return full_dest.startswith(parts[3])
    return True


def _parse_gate_wal_document(
    raw_text: str,
) -> tuple[str | None, list[tuple[str, str, tuple[int, int]]], bool, bool]:
    if "\r" in raw_text:
        raise ValueError("CR character is forbidden in gate WAL")
    if raw_text == "":
        return None, [], False, True
    if "\n" not in raw_text:
        if "#record_gates_txn_v3".startswith(
            raw_text
        ) or "#record_gates_txn_v2".startswith(raw_text):
            return None, [], False, True
        raise ValueError(
            f"missing or unrecognized gate WAL header ({raw_text!r})"
        )
    chunks = raw_text.split("\n")
    hdr = chunks[0]
    if hdr == "#record_gates_txn_v3":
        version = "v3"
    elif hdr == "#record_gates_txn_v2":
        version = "v2"
    else:
        raise ValueError(f"missing or unrecognized gate WAL header ({hdr!r})")
    tracked: list[tuple[str, str, tuple[int, int]]] = []
    saw_committed = False
    for line_body in chunks[1:-1]:
        if saw_committed:
            raise ValueError(f"trailing content after COMMITTED ({line_body!r})")
        if not line_body or line_body.startswith("#"):
            raise ValueError(
                f"unexpected blank or comment line in gate WAL ({line_body!r})"
            )
        if line_body == "COMMITTED":
            if version != "v3" or not tracked:
                raise ValueError("unexpected COMMITTED footer in gate WAL")
            if "gates.json" not in [dn for _, dn, _ in tracked]:
                raise ValueError(
                    "COMMITTED footer without gates.json record in gate WAL"
                )
            saw_committed = True
            continue
        if "\t" in line_body:
            raise ValueError(f"malformed gate WAL entry ({line_body!r})")
        parts = line_body.split(" ")
        if not (
            len(parts) == 4
            and parts[0].isascii()
            and parts[0].isdigit()
            and parts[1].isascii()
            and parts[1].isdigit()
            and _is_gate_txn_artifact_name(parts[3])
            and _is_gate_txn_temp_name(parts[2], parts[3])
        ):
            raise ValueError(f"malformed gate WAL entry ({line_body!r})")
        tracked.append((parts[2], parts[3], (int(parts[0]), int(parts[1]))))
    tail = chunks[-1]
    has_truncated_tail = False
    if tail != "":
        if saw_committed:
            raise ValueError(f"trailing content after COMMITTED ({tail!r})")
        if (
            version == "v3"
            and tracked
            and "gates.json" in [dn for _, dn, _ in tracked]
            and "COMMITTED".startswith(tail)
        ):
            has_truncated_tail = True
        elif _is_truncated_gate_wal_record_prefix(tail):
            has_truncated_tail = True
        else:
            raise ValueError(f"malformed gate WAL entry ({tail!r})")
    return version, tracked, saw_committed, has_truncated_tail


def _verify_no_uncommitted_gate_wal(label: str, wal_dir: pathlib.Path) -> None:
    wal_p = wal_dir / ".record_gates.txn"
    if not os.path.lexists(wal_p):
        return
    rflags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        wfd = os.open(str(wal_p), rflags)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise ValueError(
            f"{label} {wal_p}: unreadable or non-regular gate transaction WAL ({exc})"
        ) from exc
    wleased = False
    try:
        wst = os.fstat(wfd)
        if not stat.S_ISREG(wst.st_mode):
            raise ValueError(
                f"{label} {wal_p}: gate transaction WAL must be a regular file"
            )
        wal_di = (int(wst.st_dev), int(wst.st_ino))
        try:
            fcntl.fcntl(wfd, _F_SETSIG, signal.SIGURG)
            fcntl.fcntl(wfd, _F_SETLEASE, fcntl.F_RDLCK)
            wleased = True
        except OSError as exc:
            raise ValueError(
                f"{label} {wal_dir}: gate transaction in progress on {wal_p.name} ({exc})"
            ) from exc
        chunks: list[bytes] = []
        while True:
            buf = os.read(wfd, 65536)
            if not buf:
                break
            chunks.append(buf)
        try:
            raw_wal = b"".join(chunks).decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"{label} {wal_p}: invalid UTF-8 gate transaction WAL ({exc})"
            ) from exc
        try:
            (
                wal_ver,
                tracked_full,
                saw_committed,
                has_truncated_tail,
            ) = _parse_gate_wal_document(raw_wal)
        except ValueError as exc:
            raise ValueError(f"{label} {wal_p}: {exc}") from exc
        if wal_ver is None or has_truncated_tail:
            raise ValueError(
                f"{label} {wal_dir}: uncommitted gate transaction WAL ({wal_p.name}) present; "
                "run scripts/record_gates.py to recover"
            )
        if wal_ver == "v3" and not saw_committed:
            raise ValueError(
                f"{label} {wal_dir}: uncommitted gate transaction WAL ({wal_p.name}) present; "
                "run scripts/record_gates.py to recover"
            )
        tracked = [(dest_name, exp_di) for _, dest_name, exp_di in tracked_full]
        dest_names = [dn for dn, _ in tracked]
        if not tracked or "gates.json" not in dest_names:
            raise ValueError(
                f"{label} {wal_dir}: uncommitted gate transaction WAL ({wal_p.name}) present; "
                "run scripts/record_gates.py to recover"
            )
        for dest_name, exp_di in tracked:
            dest_p = wal_dir / dest_name
            try:
                dst = os.lstat(dest_p)
            except OSError as exc:
                raise ValueError(
                    f"{label} {wal_dir}: gate WAL artifact {dest_name} missing ({exc})"
                ) from exc
            if (
                not stat.S_ISREG(dst.st_mode)
                or (int(dst.st_dev), int(dst.st_ino)) != exp_di
            ):
                raise ValueError(
                    f"{label} {wal_dir}: gate artifact {dest_name} does not match gate WAL inode {exp_di}"
                )
        try:
            cur_wst = os.lstat(wal_p)
        except FileNotFoundError:
            return
        if (int(cur_wst.st_dev), int(cur_wst.st_ino)) != wal_di:
            raise ValueError(
                f"{label} {wal_p}: gate transaction WAL replaced concurrently during inspection"
            )
    finally:
        if wleased:
            try:
                fcntl.fcntl(wfd, _F_SETLEASE, fcntl.F_UNLCK)
            except OSError:
                pass
        os.close(wfd)


def load_and_verify_gates_file(
    label: str,
    run_dir: pathlib.Path,
    path: pathlib.Path,
    manifest: dict,
    cell_status: dict[tuple[str, ...], str],
    *,
    is_t0_commit: bool = True,
    inplace_require_indep_families: set[str] | None = None,
    out_verified_blobs: dict[str, object] | None = None,
    out_evidence_blobs: dict[str, bytes] | None = None,
    gates_bytes_override: bytes | None = None,
) -> tuple[dict, dict[str, dict]]:
    for wal_parent in dict.fromkeys((run_dir, path.parent)):
        _verify_no_uncommitted_gate_wal(label, wal_parent)
    try:
        raw_gates_bytes = (
            gates_bytes_override
            if gates_bytes_override is not None
            else _read_regular_bytes_nofollow(path)
        )
        raw_gates_txt = raw_gates_bytes.decode("utf-8", errors="strict")
    except FileNotFoundError as exc:
        raise ValueError(f"missing {label} gates JSON: {path}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"unreadable or non-regular {label} gates JSON {path}: {exc}") from exc
    if out_evidence_blobs is not None:
        out_evidence_blobs["gates.json"] = raw_gates_bytes
    payload = json.loads(raw_gates_txt)
    if payload.get("suite_id") != manifest.get("suite_id"):
        raise ValueError(
            f"{label} gates.json suite_id={payload.get('suite_id')!r} != run.yaml {manifest.get('suite_id')!r}"
        )
    if payload.get("suite_sha256") != manifest.get("suite_sha256"):
        raise ValueError(
            f"{label} gates.json suite_sha256={payload.get('suite_sha256')!r} != run.yaml {manifest.get('suite_sha256')!r}"
        )
    if payload.get("library_dirty") is not False:
        raise ValueError(f"{label} gates.json library_dirty must be false")
    if payload.get("build_profile") != "release":
        raise ValueError(
            f"{label} gates.json build_profile={payload.get('build_profile')!r} != 'release'"
        )
    if not isinstance(payload.get("build_rustc"), str) or payload.get("build_rustc") in ("", "unknown"):
        raise ValueError(f"{label} gates.json missing valid build_rustc")
    codegen_sha = str(payload.get("build_codegen_sha256") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", codegen_sha):
        raise ValueError(f"{label} gates.json missing valid 64-hex build_codegen_sha256")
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
    try:
        raw_binfo_bytes = _read_regular_bytes_nofollow(binfo_path)
        raw_binfo_txt = raw_binfo_bytes.decode("utf-8", errors="strict")
    except FileNotFoundError as exc:
        raise ValueError(f"{label}: missing timed binary-info.txt at {binfo_path}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"{label}: unreadable or non-regular binary-info.txt at {binfo_path}: {exc}"
        ) from exc
    if out_evidence_blobs is not None:
        out_evidence_blobs["binary-info.txt"] = raw_binfo_bytes
    binfo_kv: dict[str, str] = {}
    for line in raw_binfo_txt.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            binfo_kv[k.strip()] = v.strip()
    expected_binfo = {
        "pencil.commit": str(want_commit),
        "pencil.dirty": "false",
        "build.profile": "release",
        "build.rustc": payload["build_rustc"],
        "build.codegen_sha256": codegen_sha,
        "mpi.library_version": payload["mpi_library_version"],
        "mpi.library_sha256": mpi_sha,
        "fftw.available": "true" if fftw_avail else "false",
        "fftw.f64_version": f64_ver,
        "fftw.f64_sha256": f64_sha,
        "fftw.f32_version": f32_ver,
        "fftw.f32_sha256": f32_sha,
    }
    is_e2 = binfo_kv.get("build.measured_api") == "tenferro-e2"
    if is_e2 or "build_measured_api" in payload:
        expected_binfo["build.measured_api"] = payload.get("build_measured_api")
    for k, want_v in expected_binfo.items():
        if binfo_kv.get(k) != want_v:
            raise ValueError(
                f"{label}: binary-info.txt {k}={binfo_kv.get(k)!r} != gates.json {want_v!r}"
            )

    gate_host = payload.get("host")
    if not isinstance(gate_host, dict):
        raise ValueError(f"{label} gates.json missing host metadata block")
    validate_turbo_off_power(f"{label} gates.json", gate_host.get("power"))
    manifest_host = manifest.get("host") or {}
    for hk in ("hostname", "cpu", "arch", "logical_cpus", "numa", "power"):
        if gate_host.get(hk) != manifest_host.get(hk):
            raise ValueError(
                f"{label} gates.json host.{hk}={gate_host.get(hk)!r} != run.yaml host.{hk}={manifest_host.get(hk)!r}"
            )

    if payload.get("pinned") is not True:
        raise ValueError(f"{label} gates.json must be recorded under pinned.sh (pinned=true)")
    want_cpus = {
        str(k): str(v) for k, v in ((manifest.get("threads") or {}).get("cpu_sets") or {}).items()
    }
    if payload.get("cpu_sets") != want_cpus:
        raise ValueError(
            f"{label} gates.json cpu_sets={payload.get('cpu_sets')!r} != run.yaml threads.cpu_sets={want_cpus!r}"
        )
    obs_cpus = payload.get("observed_cpu_sets")
    if not isinstance(obs_cpus, dict) or set(obs_cpus) != set(want_cpus):
        raise ValueError(
            f"{label} gates.json observed_cpu_sets={obs_cpus!r} must record every budget in {want_cpus!r}"
        )
    for tkey, want_cset in sorted(want_cpus.items()):
        got_obs = obs_cpus.get(tkey)
        if parse_cpu_list(f"{label} gates.json observed_cpu_sets[{tkey}]", got_obs) != parse_cpu_list(
            f"{label} run.yaml threads.cpu_sets[{tkey}]", want_cset
        ):
            raise ValueError(
                f"{label} gates.json observed_cpu_sets[{tkey}]={got_obs!r} != declared {want_cset!r}"
            )
    expected_measured_cpu_ids = {
        str(cid)
        for want_cset in want_cpus.values()
        for cid in parse_cpu_list(f"{label} run.yaml threads.cpu_sets", want_cset)
    }
    cpu_pols = payload.get("measured_cpu_policies")
    if not isinstance(cpu_pols, dict) or set(cpu_pols) != expected_measured_cpu_ids:
        raise ValueError(
            f"{label} gates.json measured_cpu_policies keys {sorted(cpu_pols) if isinstance(cpu_pols, dict) else cpu_pols!r} "
            f"must match measured CPUs {sorted(expected_measured_cpu_ids)}"
        )
    for cid, pol in sorted(cpu_pols.items()):
        if not isinstance(pol, dict) or any(
            not isinstance(pk, str) or not pk or not isinstance(pv, str) or not pv
            for pk, pv in pol.items()
        ):
            raise ValueError(
                f"{label} gates.json measured_cpu_policies[{cid!r}]={pol!r} must be a string mapping"
            )
        gov = pol.get("governor")
        max_freq = pol.get("scaling_max_freq_khz")
        if not isinstance(gov, str) or not gov.strip():
            raise ValueError(
                f"{label} gates.json measured_cpu_policies[{cid!r}] missing required cpufreq 'governor'"
            )
        if not isinstance(max_freq, str) or not re.fullmatch(r"[1-9]\d*", max_freq):
            raise ValueError(
                f"{label} gates.json measured_cpu_policies[{cid!r}] missing valid positive 'scaling_max_freq_khz'"
            )
    timed_pol_path = run_dir / "cpu-policies.json"
    if out_evidence_blobs is not None and "cpu-policies.json" in out_evidence_blobs:
        raw_timed_pols_txt = out_evidence_blobs["cpu-policies.json"].decode(
            "utf-8", errors="strict"
        )
    else:
        try:
            raw_tpol_bytes = _read_regular_bytes_nofollow(timed_pol_path)
            raw_timed_pols_txt = raw_tpol_bytes.decode("utf-8", errors="strict")
        except FileNotFoundError as exc:
            raise ValueError(
                f"{label}: missing timed CPU policy witness {timed_pol_path}"
            ) from exc
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(
                f"{label}: unreadable or non-regular timed CPU policy witness {timed_pol_path}: {exc}"
            ) from exc
        if out_evidence_blobs is not None:
            out_evidence_blobs["cpu-policies.json"] = raw_tpol_bytes
    timed_pols = json.loads(raw_timed_pols_txt)
    if timed_pols != cpu_pols:
        raise ValueError(
            f"{label}: cpu-policies.json {timed_pols!r} != gates.json measured_cpu_policies {cpu_pols!r}"
        )
    expected_gate_guards = sorted({f"gates-{k[0]}-{k[9]}t.guard" for k in cell_status})
    got_gate_guards = payload.get("guard_logs")
    if (
        not isinstance(got_gate_guards, list)
        or len(got_gate_guards) != len(expected_gate_guards)
        or sorted(str(x) for x in got_gate_guards) != expected_gate_guards
    ):
        raise ValueError(
            f"{label} gates.json guard_logs={got_gate_guards!r} must match 1-to-1 {expected_gate_guards}"
        )
    for gname in expected_gate_guards:
        if pathlib.Path(gname).name != gname:
            raise ValueError(f"{label}: gate guard log {gname!r} must be a basename")
        verify_guard_log_contents(
            label,
            run_dir / gname,
            cset_for_guard_name(label, gname, want_cpus),
            out_evidence_blobs=out_evidence_blobs,
        )

    elf_sha = str(payload.get("pbench_elf_sha256") or "")
    lock_sha = str(payload.get("resolved_lock_sha256") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", elf_sha):
        raise ValueError(f"{label} gates.json missing valid 64-hex pbench_elf_sha256")
    if not re.fullmatch(r"[0-9a-f]{64}", lock_sha):
        raise ValueError(f"{label} gates.json missing valid 64-hex resolved_lock_sha256")

    archived_launcher = run_dir / "pbench-launch"
    try:
        archived_launcher_bytes = _read_regular_bytes_nofollow(archived_launcher)
    except FileNotFoundError as exc:
        raise ValueError(f"{label}: missing archived launcher {archived_launcher}") from exc
    except OSError as exc:
        raise ValueError(
            f"{label}: unreadable or non-regular archived launcher {archived_launcher}: {exc}"
        ) from exc
    archived_sha = hashlib.sha256(archived_launcher_bytes).hexdigest()
    if archived_sha != want_sha:
        raise ValueError(
            f"{label}: archived pbench-launch sha256={archived_sha} != run.yaml binary.sha256={want_sha}"
        )
    launcher_text = archived_launcher_bytes.decode("utf-8", errors="replace")
    if f'EXPECTED_ELF_SHA="{elf_sha}"' not in launcher_text:
        raise ValueError(
            f"{label}: gates.json pbench_elf_sha256={elf_sha} does not match archived pbench-launch EXPECTED_ELF_SHA"
        )
    if f'EXPECTED_LOCK_SHA="{lock_sha}"' not in launcher_text:
        raise ValueError(
            f"{label}: gates.json resolved_lock_sha256={lock_sha} does not match archived pbench-launch EXPECTED_LOCK_SHA"
        )

    archived_lock = run_dir / "Cargo.lock.resolved"
    try:
        archived_lock_bytes = _read_regular_bytes_nofollow(archived_lock)
    except FileNotFoundError as exc:
        raise ValueError(f"{label}: missing archived lockfile {archived_lock}") from exc
    except OSError as exc:
        raise ValueError(
            f"{label}: unreadable or non-regular archived lockfile {archived_lock}: {exc}"
        ) from exc
    if hashlib.sha256(archived_lock_bytes).hexdigest() != lock_sha:
        raise ValueError(f"{label}: archived Cargo.lock.resolved SHA-256 mismatch")
    if is_e2:
        packages = tomllib.loads(archived_lock_bytes.decode())["package"]
        names = {pkg["name"] for pkg in packages}
        if is_t0_commit or "pencil-fftw" in names or not {"tenferro-cpu", "tenferro-fft", "tenferro-tensor"} <= names:
            raise ValueError(f"{label}: tenferro-e2 does not match the measured revision and resolved lock")
    if out_evidence_blobs is not None:
        out_evidence_blobs["pbench-launch"] = archived_launcher_bytes
        out_evidence_blobs["Cargo.lock.resolved"] = archived_lock_bytes
    if out_verified_blobs is not None:
        out_verified_blobs["launcher_bytes"] = archived_launcher_bytes
        out_verified_blobs["binfo_text"] = raw_binfo_txt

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
    for cell_key, metrics in sorted(cells.items()):
        validate_gate_cell_structure(
            label,
            cell_key,
            metrics,
            is_t0_commit=is_t0_commit,
            is_e2=is_e2,
            inplace_require_indep_families=inplace_require_indep_families,
        )
    return payload, cells


def validate_gate_cell_structure(
    label: str,
    cell_key: str,
    metrics: object,
    *,
    is_t0_commit: bool = True,
    is_e2: bool = False,
    inplace_require_indep_families: set[str] | None = None,
) -> None:
    if not isinstance(metrics, dict):
        raise ValueError(f"{label} {cell_key}: cell entry must be a JSON object")
    parts = cell_key.split("/")
    if len(parts) != 10:
        raise ValueError(f"{label} {cell_key}: malformed 10-part cell key")
    family = parts[1]
    ranks = int(parts[9])
    is_local = parts[0].startswith("local-")
    f_first = parse_rank_vec(cell_key, "fwd_first_by_rank", metrics.get("fwd_first_by_rank"), ranks)
    f_steady = parse_rank_vec(cell_key, "fwd_steady_by_rank", metrics.get("fwd_steady_by_rank"), ranks)
    pfi_first = parse_rank_vec(
        cell_key, "post_fwd_inv_first_by_rank", metrics.get("post_fwd_inv_first_by_rank"), ranks
    )
    pfi_steady = parse_rank_vec(
        cell_key, "post_fwd_inv_steady_by_rank", metrics.get("post_fwd_inv_steady_by_rank"), ranks
    )
    i_steady = parse_rank_vec(cell_key, "inv_steady_by_rank", metrics.get("inv_steady_by_rank"), ranks)
    f_first_b = parse_rank_vec(
        cell_key, "fwd_first_bytes_by_rank", metrics.get("fwd_first_bytes_by_rank"), ranks
    )
    f_steady_b = parse_rank_vec(
        cell_key, "fwd_steady_bytes_by_rank", metrics.get("fwd_steady_bytes_by_rank"), ranks
    )
    pfi_first_b = parse_rank_vec(
        cell_key, "post_fwd_inv_first_bytes_by_rank", metrics.get("post_fwd_inv_first_bytes_by_rank"), ranks
    )
    pfi_steady_b = parse_rank_vec(
        cell_key, "post_fwd_inv_steady_bytes_by_rank", metrics.get("post_fwd_inv_steady_bytes_by_rank"), ranks
    )
    i_steady_b = parse_rank_vec(
        cell_key, "inv_steady_bytes_by_rank", metrics.get("inv_steady_bytes_by_rank"), ranks
    )
    t_fwd = parse_rank_vec(cell_key, "transport_fwd_by_rank", metrics.get("transport_fwd_by_rank"), ranks)
    t_inv = parse_rank_vec(cell_key, "transport_inv_by_rank", metrics.get("transport_inv_by_rank"), ranks)
    peak_live_b = parse_nonneg_int(
        cell_key, "max_rank_peak_live_bytes", metrics.get("max_rank_peak_live_bytes")
    )
    if peak_live_b <= 0:
        raise ValueError(
            f"{label} {cell_key}: max_rank_peak_live_bytes={peak_live_b} must be positive (> 0)"
        )
    parse_cpu_engine_peak_windows(
        f"{label} {cell_key}",
        metrics.get("cpu_engine_peak_windows"),
        ranks,
        family,
        is_local,
        is_t0_commit=is_t0_commit,
        is_e2=is_e2,
        raw_peak_bytes=peak_live_b,
    )
    for mf in ("plan_ms", "first_exec_ms"):
        mv = metrics.get(mf)
        if isinstance(mv, bool) or not isinstance(mv, (int, float)) or not math.isfinite(float(mv)) or float(mv) < 0.0:
            raise ValueError(
                f"{label} {cell_key}: {mf}={mv!r} must be a finite non-negative number"
            )

    inv_indep_raw = metrics.get("inv_first_independent")
    if not isinstance(inv_indep_raw, bool):
        raise ValueError(f"{label} {cell_key}: inv_first_independent={inv_indep_raw!r} must be boolean")
    i_first_raw = metrics.get("inv_first_by_rank")
    pif_first_raw = metrics.get("post_inv_fwd_first_by_rank")
    pif_steady_raw = metrics.get("post_inv_fwd_steady_by_rank")
    i_first_b_raw = metrics.get("inv_first_bytes_by_rank")
    pif_first_b_raw = metrics.get("post_inv_fwd_first_bytes_by_rank")
    pif_steady_b_raw = metrics.get("post_inv_fwd_steady_bytes_by_rank")

    window_pairs: list[tuple[str, list[int], list[int]]] = [
        ("fwd_first", f_first, f_first_b),
        ("fwd_steady", f_steady, f_steady_b),
        ("post_fwd_inv_first", pfi_first, pfi_first_b),
        ("post_fwd_inv_steady", pfi_steady, pfi_steady_b),
        ("inv_steady", i_steady, i_steady_b),
    ]
    if inv_indep_raw:
        i_first = parse_rank_vec(cell_key, "inv_first_by_rank", i_first_raw, ranks)
        pif_first = parse_rank_vec(cell_key, "post_inv_fwd_first_by_rank", pif_first_raw, ranks)
        pif_steady = parse_rank_vec(cell_key, "post_inv_fwd_steady_by_rank", pif_steady_raw, ranks)
        i_first_b = parse_rank_vec(cell_key, "inv_first_bytes_by_rank", i_first_b_raw, ranks)
        pif_first_b = parse_rank_vec(
            cell_key, "post_inv_fwd_first_bytes_by_rank", pif_first_b_raw, ranks
        )
        pif_steady_b = parse_rank_vec(
            cell_key, "post_inv_fwd_steady_bytes_by_rank", pif_steady_b_raw, ranks
        )
        window_pairs.extend(
            [
                ("inv_first", i_first, i_first_b),
                ("post_inv_fwd_first", pif_first, pif_first_b),
                ("post_inv_fwd_steady", pif_steady, pif_steady_b),
            ]
        )
        eff_pif_steady = pif_steady
    else:
        if any(
            x is not None
            for x in (
                i_first_raw,
                pif_first_raw,
                pif_steady_raw,
                i_first_b_raw,
                pif_first_b_raw,
                pif_steady_b_raw,
            )
        ):
            raise ValueError(
                f"{label} {cell_key}: non-independent inverse-first cell must emit null inverse-first window fields"
            )
        req_indep_inplace = (not is_t0_commit) and (
            family in (inplace_require_indep_families or set())
        )
        if is_local or "_inplace_" not in family or req_indep_inplace:
            raise ValueError(
                f"{label} {cell_key}: family {family!r} requires independent inverse-first measurement "
                "(inv_first_independent=true; only stateful *InPlaceArray distributed families not yet active "
                "or committed historical runs listed in thresholds.distributed_inplace_independent_inv_first "
                "exempt_historical_runs may omit it)"
            )
        eff_pif_steady = f_steady

    for wname, calls_vec, bytes_vec in window_pairs:
        for r in range(ranks):
            if (calls_vec[r] == 0) != (bytes_vec[r] == 0):
                raise ValueError(
                    f"{label} contradictory call/byte counts {cell_key} {wname} rank {r}: "
                    f"calls={calls_vec[r]}, bytes={bytes_vec[r]}"
                )
    for r in range(ranks):
        if (
            f_steady[r] < t_fwd[r]
            or eff_pif_steady[r] < t_fwd[r]
            or pfi_steady[r] < t_inv[r]
            or i_steady[r] < t_inv[r]
        ):
            raise ValueError(
                f"{label} invalid transport allocation split {cell_key} rank {r}: "
                f"steady=({f_steady[r]},{pfi_steady[r]},{i_steady[r]},{eff_pif_steady[r]}) "
                f"< transport=({t_fwd[r]},{t_inv[r]})"
            )


MEASUREMENT_HARNESS_PATHS = (
    "Cargo.toml",
    "Cargo.lock",
    "requirements.txt",
    "pbench",
    "scripts/build_for_pencil_rev.sh",
    "scripts/record_run.py",
    "scripts/record_gates.py",
    "benchmarks/scripts",
    "benchmarks/profiles.yaml",
    "benchmarks/campaign.yaml",
)


def harness_measurement_sources_match(
    repo_root: pathlib.Path | None,
    base_commit: str,
    cand_commit: str,
) -> tuple[bool, str]:
    if base_commit == cand_commit:
        return True, ""
    has_git = repo_root is not None
    if has_git:
        try:
            os.stat(repo_root / ".git")  # unlike Path.exists(), raises ESTALE/EIO
        except (FileNotFoundError, NotADirectoryError):
            has_git = False
    if not has_git:
        return (
            False,
            f"harness revision mismatch: baseline={base_commit!r} vs candidate={cand_commit!r}",
        )
    for cm_label, cm_val in (("baseline", base_commit), ("candidate", cand_commit)):
        cat_proc = _run_subprocess_checked(
            ["git", "-C", str(repo_root), "cat-file", "-e", f"{cm_val}^{{commit}}"],
            capture_output=True,
            check=False,
        )
        if cat_proc.returncode != 0:
            return (
                False,
                f"harness.{cm_label} commit {cm_val} not found in git history of {repo_root}",
            )
    diff_proc = _run_subprocess_checked(
        [
            "git",
            "-C",
            str(repo_root),
            "diff",
            "--name-only",
            base_commit,
            cand_commit,
            "--",
            *MEASUREMENT_HARNESS_PATHS,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if diff_proc.returncode != 0:
        return (
            False,
            f"failed to diff measurement harness paths between {base_commit[:12]} and {cand_commit[:12]}",
        )
    changed = [line.strip() for line in diff_proc.stdout.splitlines() if line.strip()]
    if changed:
        return (
            False,
            f"harness revision mismatch across measurement-affecting paths {changed}: "
            f"baseline={base_commit!r} vs candidate={cand_commit!r}",
        )
    return True, ""


def check_comparability(
    base_manifest: dict,
    cand_manifest: dict,
    base_gates_meta: dict,
    cand_gates_meta: dict,
    expected_t0_sha: str,
    max_paired_age_hours: float,
    *,
    repo_root: pathlib.Path | None = None,
) -> list[str]:
    errs: list[str] = []
    base_commit = (base_manifest.get("library") or {}).get("commit")
    if base_commit != expected_t0_sha:
        errs.append(f"baseline library.commit={base_commit!r} != T0 {expected_t0_sha!r}")
    cand_commit = (cand_manifest.get("library") or {}).get("commit")
    if cand_commit != expected_t0_sha:
        try:
            bts = parse_aware_iso_timestamp("baseline", base_manifest.get("timestamp"))
            cts = parse_aware_iso_timestamp("candidate", cand_manifest.get("timestamp"))
            delta_hours = (cts - bts).total_seconds() / 3600.0
            if delta_hours < 0.0:
                errs.append(
                    f"paired T0 baseline ({base_manifest.get('timestamp')}) was recorded after "
                    f"candidate ({cand_manifest.get('timestamp')}); record T0 before measuring candidate"
                )
            elif delta_hours > max_paired_age_hours:
                errs.append(
                    f"paired T0 baseline age {delta_hours:.2f}h exceeds max_paired_baseline_age_hours={max_paired_age_hours}h "
                    "(re-record paired T0 and candidate runs on the current host session)"
                )
        except (ValueError, TypeError) as exc:
            errs.append(f"invalid ISO-8601 timestamp in run.yaml: {exc}")
    for field in ("suite_id", "target_profile"):
        if base_manifest.get(field) != cand_manifest.get(field):
            errs.append(
                f"{field} mismatch: {base_manifest.get(field)!r} vs {cand_manifest.get(field)!r}"
            )
    b_ssha = base_manifest.get("suite_sha256")
    c_ssha = cand_manifest.get("suite_sha256")
    if (
        not isinstance(b_ssha, str)
        or not re.fullmatch(r"[0-9a-f]{64}", b_ssha)
        or not isinstance(c_ssha, str)
        or not re.fullmatch(r"[0-9a-f]{64}", c_ssha)
        or b_ssha != c_ssha
    ):
        errs.append(f"suite_sha256 invalid or mismatched: {b_ssha!r} vs {c_ssha!r}")
    harness_pair: tuple[str, str] | None = None
    for ident_key in ("harness", "toolkit"):
        b_id = base_manifest.get(ident_key) or {}
        c_id = cand_manifest.get(ident_key) or {}
        b_cm = b_id.get("commit")
        c_cm = c_id.get("commit")
        if (
            not isinstance(b_cm, str)
            or not re.fullmatch(r"[0-9a-f]{40}", b_cm)
            or not isinstance(c_cm, str)
            or not re.fullmatch(r"[0-9a-f]{40}", c_cm)
            or b_id.get("dirty") is not False
            or c_id.get("dirty") is not False
        ):
            errs.append(
                f"{ident_key} revision mismatch: baseline={b_cm!r} (dirty={b_id.get('dirty')!r}) "
                f"vs candidate={c_cm!r} (dirty={c_id.get('dirty')!r})"
            )
            continue
        if ident_key == "harness":
            harness_pair = (b_cm, c_cm)
        elif b_cm != c_cm:
            errs.append(
                f"{ident_key} revision mismatch: baseline={b_cm!r} (dirty={b_id.get('dirty')!r}) "
                f"vs candidate={c_cm!r} (dirty={c_id.get('dirty')!r})"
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
        "build_codegen_sha256",
        "mpi_library_version",
        "mpi_library_sha256",
        "fftw_available",
        "fftw_f64_version",
        "fftw_f64_sha256",
        "fftw_f32_version",
        "fftw_f32_sha256",
        "measured_cpu_policies",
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
    # The git-backed harness comparison runs last and only when nothing else failed, so a
    # transient git fault cannot mask a violation that is already certain.
    if harness_pair is not None and not errs:
        ok_h, h_err = harness_measurement_sources_match(repo_root, *harness_pair)
        if not ok_h:
            errs.append(h_err)
    return errs


def check_noise(
    label: str,
    manifest: dict,
    per_cell_sets: dict[tuple[str, ...], list[list[float]]],
    noise_cfg: dict,
    busy: set[tuple[int, str, str]] = frozenset(),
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
    set_median_sets = set_median_min_sets(noise_cfg, manifest)
    if set_median_sets is not None and sets < set_median_sets:
        raise ValueError(
            f"{label}: aa={sets} < set_median_suites.{manifest.get('suite_id')}={set_median_sets}"
        )

    noisy: list[str] = []
    for key in sorted(per_cell_sets):
        sample_lists = per_cell_sets[key]
        if set_median_sets is not None:
            # Outlier sets (isolated noisy rows, busy retries) are excluded from the cell, up to
            # MAX_OUTLIER_SETS. On the retained sets, a split near the median or a slow majority
            # (the recorded value is then the slow mode) is INCONCLUSIVE.
            outliers = cell_outliers(key, sample_lists, busy, max_rel)
            if len(outliers) > MAX_OUTLIER_SETS:
                noisy.append(
                    f"{label} outlier sets {canonical_key(key)}: {len(outliers)}/{sets} > {MAX_OUTLIER_SETS} ("
                    + "; ".join(f"set{i}: {r}" for i, r in sorted(outliers.items()))
                    + ")"
                )
                continue
            kept = [statistics.median(v) for i, v in enumerate(sample_lists) if i not in outliers]
            cross_spread = relative_half_iqr(kept)
            modes = set_median_modes(sample_lists, max_rel, outliers)
            slow = modes["slow_sets"]
            if cross_spread > max_rel or 2 * slow > len(kept):
                noisy.append(
                    f"{label} cross-set {canonical_key(key)}: set_median_half_iqr={cross_spread:.4f} "
                    f"(max {max_rel:.4f}), {slow}/{len(kept)} slow retained set(s), fast mode "
                    f"{modes['fast_mode_ms']:.6f} ms, slow mode {modes['slow_mode_ms'] or 0.0:.6f} ms"
                )
            continue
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


# The declared exact family set whose measured plan builds a fresh empty `CpuEngine` inside
# its gate window (`#235` E0): local `c2c_nd_inplace` and the unified C2C/R2C/C2R CPU and
# native candidates. The E0 calibration grid must not expand with E2.
CPU_ENGINE_PEAK_FAMILIES = frozenset(
    {
        "c2c_nd_inplace",
        "dist_c2c_a2a",
        "dist_c2c_p2p",
        "dist_c2c_rank9_a2a",
        "dist_c2c_rank9_p2p",
        "dist_c2c_inplace_a2a",
        "dist_c2c_inplace_p2p",
        "dist_c2c_rank9_inplace_a2a",
        "dist_c2c_rank9_inplace_p2p",
        "dist_r2c_a2a",
        "dist_r2c_p2p",
        "dist_c2r_a2a",
        "dist_c2r_p2p",
    }
)

E2_ENGINE_PEAK_FAMILIES = CPU_ENGINE_PEAK_FAMILIES | {
    "c2c_1d", "r2c_1d", "c2r_1d", "dht_1d",
    *(f"r2r_{kind}{n}" for kind in ("dct", "dst") for n in range(1, 5)),
    *(f"dist_{kind}_{method}" for kind in ("r2r_dct2", "r2r_inplace", "dht", "dht_inplace")
      for method in ("a2a", "p2p")),
}

CPU_ENGINE_PEAK_FIELDS = (
    "constructor_peak_bytes",
    "constructor_retained_bytes",
    "after_constructor_peak_bytes",
)
FFT_READY_PEAK_FIELDS = (
    "before_plan_ready_peak_bytes",
    "fftw_install_retained_bytes",
)


def parse_cpu_engine_peak_windows(
    cell_key: str,
    raw: object,
    ranks: int,
    family: str,
    is_local: bool,
    *,
    is_t0_commit: bool,
    raw_peak_bytes: int,
    is_e2: bool = False,
) -> list[list[dict[str, int]]] | None:
    """Validate the empty-`CpuEngine` peak split of one gate cell.

    Returns the windows in measurement order (`forward_first`, then `inverse_first` when the
    cell measures two independent windows), or `None` when the cell declares none.
    """
    families = E2_ENGINE_PEAK_FAMILIES if is_e2 else CPU_ENGINE_PEAK_FAMILIES
    if raw is None:
        if is_e2 and family in families:
            raise ValueError(f"{cell_key}: missing E2 cpu_engine_peak_windows")
        return None
    if is_t0_commit:
        raise ValueError(
            f"{cell_key}: T0 cells must not declare cpu_engine_peak_windows; the split is a "
            "post-T0 candidate diagnostic, never a baseline adjustment"
        )
    if family not in families:
        raise ValueError(
            f"{cell_key}: family {family!r} is not in the declared cpu_engine_peak_windows "
            f"family set {sorted(families)}"
        )
    expected_windows = 1 if (not is_local and "_inplace_" in family) else 2
    if not isinstance(raw, dict) or set(raw) != {"forward_first", "inverse_first"}:
        raise ValueError(
            f"{cell_key}: cpu_engine_peak_windows={raw!r} must be a mapping of exactly "
            "{forward_first, inverse_first}"
        )
    windows: list[list[dict[str, int]]] = []
    legacy_fields = set(CPU_ENGINE_PEAK_FIELDS)
    current_fields = legacy_fields | set(FFT_READY_PEAK_FIELDS)
    schema = current_fields if is_e2 else None
    native = cell_key.rsplit("/", 2)[-2] == "fftw"
    for name in ("forward_first", "inverse_first"):
        entries = raw[name]
        if name == "inverse_first" and expected_windows == 1:
            if entries is not None:
                raise ValueError(
                    f"{cell_key}: cpu_engine_peak_windows.inverse_first must be null for a "
                    "family measured in one window"
                )
            continue
        if not isinstance(entries, list) or len(entries) != ranks:
            raise ValueError(
                f"{cell_key}: cpu_engine_peak_windows.{name}={entries!r} must be a list of "
                f"length {ranks}"
            )
        window: list[dict[str, int]] = []
        for rank, entry in enumerate(entries):
            fields = set(entry) if isinstance(entry, dict) else set()
            if fields not in (legacy_fields, current_fields) or (schema is not None and fields != schema):
                raise ValueError(f"{cell_key}: invalid or mixed cpu_engine_peak_windows schema at {name}[{rank}]")
            schema = fields
            parsed: dict[str, int] = {}
            for field in entry:
                value = entry[field]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(
                        f"{cell_key}: cpu_engine_peak_windows.{name}[{rank}].{field}={value!r} "
                        "must be a non-negative integer"
                    )
                parsed[field] = int(value)
            if parsed["constructor_retained_bytes"] > parsed["constructor_peak_bytes"]:
                raise ValueError(
                    f"{cell_key}: cpu_engine_peak_windows.{name}[{rank}] retains "
                    f"{parsed['constructor_retained_bytes']} B above its constructor peak "
                    f"{parsed['constructor_peak_bytes']} B"
                )
            if parsed["constructor_retained_bytes"] >= parsed["after_constructor_peak_bytes"]:
                raise ValueError(
                    f"{cell_key}: cpu_engine_peak_windows.{name}[{rank}] after-constructor peak "
                    f"{parsed['after_constructor_peak_bytes']} B does not exceed the retained "
                    f"{parsed['constructor_retained_bytes']} B"
                )
            if fields == current_fields:
                ready = parsed["before_plan_ready_peak_bytes"]
                fftw = parsed["fftw_install_retained_bytes"]
                if (ready > parsed["after_constructor_peak_bytes"]
                        or ready < parsed["constructor_retained_bytes"] + fftw
                        or (fftw != 0 and not native)):
                    raise ValueError(f"{cell_key}: invalid FFT setup split at {name}[{rank}]")
            window.append(parsed)
        windows.append(window)
    recomputed = max(
        max(entry["constructor_peak_bytes"], entry["after_constructor_peak_bytes"])
        for window in windows
        for entry in window
    )
    if recomputed != raw_peak_bytes:
        raise ValueError(
            f"{cell_key}: max_rank_peak_live_bytes={raw_peak_bytes} does not equal the "
            f"recorded peak {recomputed} of max(constructor_peak, after_constructor_peak)"
        )
    return windows


def cpu_engine_adjusted_peak_bytes(windows: list[list[dict[str, int]]]) -> int:
    """Peak live bytes with the empty engine's retained bytes removed, per rank and window."""
    return max(
        entry["after_constructor_peak_bytes"] - entry["constructor_retained_bytes"]
        for window in windows
        for entry in window
    )


E0_FFT_CALIBRATION_PATH = "benchmarks/e0-fft-memory.json"
E0_FFT_BUILD_FIELDS = (
    "build_profile", "build_rustc", "build_codegen_sha256",
    "mpi_library_sha256", "fftw_f32_sha256", "fftw_f64_sha256",
)


def gate_memory_fingerprint(metrics: dict) -> str:
    stable = {k: v for k, v in metrics.items() if k not in ("plan_ms", "first_exec_ms")}
    encoded = json.dumps(stable, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def harness_measurement_fingerprint(repo: pathlib.Path, revision: str) -> str:
    result = _run_subprocess_checked(
        ["git", "-C", str(repo), "ls-tree", "-rz", revision, "--", *MEASUREMENT_HARNESS_PATHS],
        capture_output=True, check=False,
    )
    if result.returncode != 0 or not result.stdout:
        raise ValueError(f"cannot fingerprint measurement sources at {revision}")
    return hashlib.sha256(result.stdout).hexdigest()


def calibrated_fft_peak_bytes(key: str, windows: list[list[dict[str, int]]], raw: object, base_peak: int) -> int:
    if not isinstance(raw, list) or len(raw) != len(windows):
        raise ValueError(f"{key}: FFT calibration has the wrong window count")
    peaks = []
    for recorded, owners in zip(windows, raw, strict=True):
        if not isinstance(owners, list) or len(owners) != len(recorded):
            raise ValueError(f"{key}: FFT calibration has the wrong rank count")
        for live, owner in zip(recorded, owners, strict=True):
            t0, candidate, fftw = parse_rank_vec(key, "calibrated FFT bytes", owner, 3)
            ready, install = (live.get(k) for k in FFT_READY_PEAK_FIELDS)
            retained = live["constructor_retained_bytes"]
            if (ready is None or fftw != install or t0 > base_peak
                    or candidate + fftw + retained > ready):
                raise ValueError(f"{key}: FFT calibration does not fit the measured setup")
            delta = max(candidate + fftw - t0, 0)
            peaks.append(max(ready, live["after_constructor_peak_bytes"] - delta) - retained)
    return max(peaks)


def e0_fft_calibrated_peaks(
    policy: dict | None, repo: pathlib.Path, ref: str | None,
    baseline: dict, candidate: dict, gmeta: dict, base_gates: dict, cand_gates: dict,
) -> dict[str, int]:
    """Compare E0 from the policy ref in CI, or from the checkout for local checks."""
    if (policy is None or candidate["suite_id"] != "pencil-distributed"
            or candidate["library"]["commit"] != policy["candidate_commit"]):
        return {}
    if ref is None:
        raw = _read_regular_bytes_nofollow(repo / E0_FFT_CALIBRATION_PATH)
    else:
        sha = resolve_git_branch_or_commit_ref(repo, ref)
        result = _run_subprocess_checked(
            ["git", "-C", str(repo), "show", f"{sha}:{E0_FFT_CALIBRATION_PATH}"],
            capture_output=True, check=False,
        )
        if result.returncode != 0:
            raise ValueError(f"{ref}: missing trusted {E0_FFT_CALIBRATION_PATH}")
        raw = result.stdout
    if hashlib.sha256(raw).hexdigest() != policy["sha256"]:
        raise ValueError("E0 FFT memory calibration digest mismatch")
    data = json.loads(raw)
    identity = {
        "t0_commit": baseline["library"]["commit"],
        "candidate_commit": candidate["library"]["commit"],
        "target_profile": candidate["target_profile"],
        "hostname": candidate["host"]["hostname"],
        "suite_sha256": candidate["suite_sha256"],
        "build": {k: gmeta[k] for k in E0_FFT_BUILD_FIELDS},
    }
    if not isinstance(data, dict) or data.get("identity") != identity:
        raise ValueError("E0 FFT memory calibration was recorded for a different pair or environment")
    # Compare sources rather than requiring the calibration's original commit to
    # stay reachable after a squash merge.
    actual_harness = harness_measurement_fingerprint(repo, candidate["harness"]["commit"])
    if data.get("harness_measurement_sha256") != actual_harness:
        raise ValueError("E0 FFT calibration has different measurement sources")
    cells = data.get("cells")
    expected = {k for k in cand_gates if k.split("/")[1] in CPU_ENGINE_PEAK_FAMILIES}
    if not isinstance(cells, dict) or not expected or cells.keys() != expected or not expected <= base_gates.keys():
        raise ValueError("E0 FFT memory calibration has a different spectral cell grid")
    peaks = {}
    for key, entry in cells.items():
        before, after = base_gates[key], cand_gates[key]
        if (not isinstance(entry, dict) or set(entry) != {"t0", "candidate", "windows"}
                or entry["t0"] != gate_memory_fingerprint(before)
                or entry["candidate"] != gate_memory_fingerprint(after)):
            raise ValueError(f"{key}: recorded memory fields differ from the E0 FFT calibration")
        parts = key.split("/")
        windows = parse_cpu_engine_peak_windows(
            key, after.get("cpu_engine_peak_windows"), int(parts[-1]), parts[1], False,
            is_t0_commit=False, raw_peak_bytes=after["max_rank_peak_live_bytes"],
        )
        if windows is None:
            raise ValueError(f"{key}: missing FFT setup measurements")
        peaks[key] = calibrated_fft_peak_bytes(key, windows, entry["windows"], before["max_rank_peak_live_bytes"])
    return peaks


def check_verify_local_allocations(
    label: str,
    verified_local_allocs: dict[tuple[str, ...], tuple[int, int, int, int]],
    thresh: dict,
    *,
    is_t0_commit: bool,
    required_nd_groups: set[tuple[str, ...]] | None = None,
) -> list[str]:
    max_local_steady = int(thresh["max_local_plan_steady_allocs"])
    nd_cand_families = {str(x) for x in (thresh.get("local_nd_candidate_families") or [])}
    max_local_nd_scale = int(thresh.get("max_local_nd_candidate_shape_scaling_allocs", 0))

    failures: list[str] = []
    nd_groups: dict[tuple[str, ...], list[tuple[str, int, int, int, int]]] = {}
    for base_key, (va, vb, iva, ivb) in sorted(verified_local_allocs.items()):
        regime, fam, dt, order, m, n, k, batch, row, thr = base_key
        if (va == 0) != (vb == 0) or (iva == 0) != (ivb == 0):
            failures.append(
                f"{label} contradictory local verify call/byte counts {canonical_key(base_key)}: "
                f"fwd=({va} calls, {vb} B), inv=({iva} calls, {ivb} B)"
            )
            continue
        if is_t0_commit or fam not in nd_cand_families:
            if (
                va > max_local_steady
                or iva > max_local_steady
                or (max_local_steady == 0 and (vb > 0 or ivb > 0))
            ):
                failures.append(
                    f"{label} local verify steady-state allocation regression {canonical_key(base_key)}: "
                    f"fwd_order={va} ({vb} B), inv_order={iva} ({ivb} B) > {max_local_steady}"
                )
        else:
            gkey = (regime, fam, dt, order, batch, row, thr)
            shape_tag = f"{m}x{k}x{n}"
            nd_groups.setdefault(gkey, []).append((shape_tag, va, vb, iva, ivb))

    if not is_t0_commit:
        for gkey in sorted((required_nd_groups or set()) | set(nd_groups)):
            entries = nd_groups.get(gkey, [])
            if len(entries) < 2:
                failures.append(
                    f"{label} local ND verify shape-scaling check requires at least 2 active shapes for {gkey}, "
                    f"got {[e[0] for e in entries]}"
                )
                continue
            vals = [e[1] for e in entries]
            bvals = [e[2] for e in entries]
            ivals = [e[3] for e in entries]
            ibvals = [e[4] for e in entries]
            if (
                (max(vals) - min(vals)) > max_local_nd_scale
                or (max(ivals) - min(ivals)) > max_local_nd_scale
                or (max(bvals) - min(bvals)) > 0
                or (max(ibvals) - min(ibvals)) > 0
            ):
                failures.append(
                    f"{label} local ND verify steady-state shape-scaling allocation regression {gkey}: "
                    f"verify_steady_allocs={vals}, verify_steady_alloc_bytes={bvals}, "
                    f"verify_inv_steady_allocs={ivals}, verify_inv_steady_alloc_bytes={ibvals}"
                )
    return failures


def check_intrinsic_allocations(
    label: str,
    gates_cells: dict[str, dict],
    thresh: dict,
    *,
    is_t0_commit: bool,
    is_e2: bool = False,
    inplace_require_indep_families: set[str] | None = None,
    required_nd_groups: set[tuple[str, ...]] | None = None,
    multi_shape_dist_groups: set[tuple[str, ...]] | None = None,
) -> tuple[list[str], dict[str, tuple]]:
    max_local_first = int(thresh["max_local_plan_first_allocs"])
    max_local_steady = int(thresh["max_local_plan_steady_allocs"])
    nd_cand_families = {str(x) for x in (thresh.get("local_nd_candidate_families") or [])}
    max_local_nd_scale = int(thresh.get("max_local_nd_candidate_shape_scaling_allocs", 0))
    max_dist_warmup = int(thresh["max_distributed_first_call_warmup_allocs"])
    max_dist_shape_scale = int(thresh["max_distributed_shape_scaling_allocs"])

    failures: list[str] = []
    parsed: dict[str, tuple] = {}
    local_nd_shape_groups: dict[tuple[str, ...], list[tuple[str, dict[str, int]]]] = {}
    dist_shape_groups: dict[tuple[str, ...], list[tuple]] = {}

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
            pfi_steady = parse_rank_vec(
                cell_key, "post_fwd_inv_steady_by_rank", metrics.get("post_fwd_inv_steady_by_rank"), ranks
            )
            i_steady = parse_rank_vec(cell_key, "inv_steady_by_rank", metrics.get("inv_steady_by_rank"), ranks)
            f_first_b = parse_rank_vec(
                cell_key, "fwd_first_bytes_by_rank", metrics.get("fwd_first_bytes_by_rank"), ranks
            )
            f_steady_b = parse_rank_vec(
                cell_key, "fwd_steady_bytes_by_rank", metrics.get("fwd_steady_bytes_by_rank"), ranks
            )
            pfi_first_b = parse_rank_vec(
                cell_key,
                "post_fwd_inv_first_bytes_by_rank",
                metrics.get("post_fwd_inv_first_bytes_by_rank"),
                ranks,
            )
            pfi_steady_b = parse_rank_vec(
                cell_key,
                "post_fwd_inv_steady_bytes_by_rank",
                metrics.get("post_fwd_inv_steady_bytes_by_rank"),
                ranks,
            )
            i_steady_b = parse_rank_vec(
                cell_key, "inv_steady_bytes_by_rank", metrics.get("inv_steady_bytes_by_rank"), ranks
            )
            t_fwd = parse_rank_vec(cell_key, "transport_fwd_by_rank", metrics.get("transport_fwd_by_rank"), ranks)
            t_inv = parse_rank_vec(cell_key, "transport_inv_by_rank", metrics.get("transport_inv_by_rank"), ranks)
            peak_b = parse_nonneg_int(
                cell_key, "max_rank_peak_live_bytes", metrics.get("max_rank_peak_live_bytes")
            )
            if peak_b <= 0:
                raise ValueError(
                    f"{cell_key}: max_rank_peak_live_bytes={peak_b} must be positive (> 0)"
                )
            engine_windows = parse_cpu_engine_peak_windows(
                cell_key,
                metrics.get("cpu_engine_peak_windows"),
                ranks,
                family,
                is_local,
                is_t0_commit=is_t0_commit,
                is_e2=is_e2,
                raw_peak_bytes=peak_b,
            )
            peak_effective = peak_b
            if engine_windows is not None and thresh.get(
                "exclude_empty_cpu_engine_live_bytes", False
            ) is True:
                peak_effective = cpu_engine_adjusted_peak_bytes(engine_windows)
            inv_indep_raw = metrics.get("inv_first_independent")
            if not isinstance(inv_indep_raw, bool):
                raise ValueError(f"{cell_key}: inv_first_independent={inv_indep_raw!r} must be boolean")
            inv_indep = inv_indep_raw
            i_first_raw = metrics.get("inv_first_by_rank")
            pif_first_raw = metrics.get("post_inv_fwd_first_by_rank")
            pif_steady_raw = metrics.get("post_inv_fwd_steady_by_rank")
            i_first_b_raw = metrics.get("inv_first_bytes_by_rank")
            pif_first_b_raw = metrics.get("post_inv_fwd_first_bytes_by_rank")
            pif_steady_b_raw = metrics.get("post_inv_fwd_steady_bytes_by_rank")
            if inv_indep:
                i_first = parse_rank_vec(cell_key, "inv_first_by_rank", i_first_raw, ranks)
                pif_first = parse_rank_vec(
                    cell_key, "post_inv_fwd_first_by_rank", pif_first_raw, ranks
                )
                pif_steady = parse_rank_vec(
                    cell_key, "post_inv_fwd_steady_by_rank", pif_steady_raw, ranks
                )
                i_first_b = parse_rank_vec(
                    cell_key, "inv_first_bytes_by_rank", i_first_b_raw, ranks
                )
                pif_first_b = parse_rank_vec(
                    cell_key, "post_inv_fwd_first_bytes_by_rank", pif_first_b_raw, ranks
                )
                pif_steady_b = parse_rank_vec(
                    cell_key, "post_inv_fwd_steady_bytes_by_rank", pif_steady_b_raw, ranks
                )
            else:
                i_first = pif_first = pif_steady = None
                i_first_b = pif_first_b = pif_steady_b = None
        except ValueError as exc:
            failures.append(f"{label} {exc}")
            continue

        if not inv_indep:
            if any(
                x is not None
                for x in (
                    i_first_raw,
                    pif_first_raw,
                    pif_steady_raw,
                    i_first_b_raw,
                    pif_first_b_raw,
                    pif_steady_b_raw,
                )
            ):
                failures.append(
                    f"{label} {cell_key}: non-independent inverse-first cell must emit null inverse-first window fields"
                )
                continue
            req_indep_inplace = (not is_t0_commit) and (
                family in (inplace_require_indep_families or set())
            )
            if is_local or "_inplace_" not in family or req_indep_inplace:
                failures.append(
                    f"{label} {cell_key}: family {family!r} requires independent inverse-first measurement "
                    "(inv_first_independent=true; only stateful *InPlaceArray distributed families not yet active "
                    "or committed historical runs listed in thresholds.distributed_inplace_independent_inv_first "
                    "exempt_historical_runs may omit it)"
                )
                continue

        window_pairs: list[tuple[str, list[int], list[int]]] = [
            ("fwd_first", f_first, f_first_b),
            ("fwd_steady", f_steady, f_steady_b),
            ("post_fwd_inv_first", pfi_first, pfi_first_b),
            ("post_fwd_inv_steady", pfi_steady, pfi_steady_b),
            ("inv_steady", i_steady, i_steady_b),
        ]
        if (
            inv_indep
            and i_first is not None
            and i_first_b is not None
            and pif_first is not None
            and pif_first_b is not None
            and pif_steady is not None
            and pif_steady_b is not None
        ):
            window_pairs.extend(
                [
                    ("inv_first", i_first, i_first_b),
                    ("post_inv_fwd_first", pif_first, pif_first_b),
                    ("post_inv_fwd_steady", pif_steady, pif_steady_b),
                ]
            )
        bad_pair = False
        for wname, calls_vec, bytes_vec in window_pairs:
            for r in range(ranks):
                if (calls_vec[r] == 0) != (bytes_vec[r] == 0):
                    failures.append(
                        f"{label} contradictory call/byte counts {cell_key} {wname} rank {r}: "
                        f"calls={calls_vec[r]}, bytes={bytes_vec[r]}"
                    )
                    bad_pair = True
        if bad_pair:
            continue

        eff_pif_steady = pif_steady if pif_steady is not None else f_steady
        eff_pif_steady_b = pif_steady_b if pif_steady_b is not None else f_steady_b
        for r in range(ranks):
            if (
                f_steady[r] < t_fwd[r]
                or eff_pif_steady[r] < t_fwd[r]
                or pfi_steady[r] < t_inv[r]
                or i_steady[r] < t_inv[r]
            ):
                failures.append(
                    f"{label} invalid transport allocation split {cell_key} rank {r}: "
                    f"steady=({f_steady[r]},{pfi_steady[r]},{i_steady[r]},{eff_pif_steady[r]}) "
                    f"< transport=({t_fwd[r]},{t_inv[r]})"
                )

        nt_fwd = [f_steady[r] - t_fwd[r] for r in range(ranks)]
        nt_pfi = [pfi_steady[r] - t_inv[r] for r in range(ranks)]
        nt_inv = [i_steady[r] - t_inv[r] for r in range(ranks)]
        nt_pif = [eff_pif_steady[r] - t_fwd[r] for r in range(ranks)]
        parsed[cell_key] = (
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
            peak_b,
            inv_indep,
            peak_effective,
        )

        if is_local:
            if (
                not inv_indep
                or i_first is None
                or pif_first is None
                or pif_steady is None
                or i_first_b is None
                or pif_first_b is None
                or pif_steady_b is None
            ):
                failures.append(f"{label} local cell must measure independent inverse-first: {cell_key}")
            elif not is_t0_commit and family in nd_cand_families:
                group_key = (parts[0], parts[1], parts[2], parts[3], parts[7], parts[8], parts[9])
                shape_tag = f"{parts[4]}x{parts[5]}x{parts[6]}"
                local_nd_shape_groups.setdefault(group_key, []).append(
                    (
                        shape_tag,
                        {
                            "fwd_steady": f_steady[0],
                            "post_fwd_inv_steady": pfi_steady[0],
                            "inv_steady": i_steady[0],
                            "post_inv_fwd_steady": pif_steady[0],
                            "fwd_warmup": f_first[0] - f_steady[0],
                            "post_fwd_inv_warmup": pfi_first[0] - pfi_steady[0],
                            "inv_warmup": i_first[0] - i_steady[0],
                            "post_inv_fwd_warmup": pif_first[0] - pif_steady[0],
                            "fwd_steady_bytes": f_steady_b[0],
                            "post_fwd_inv_steady_bytes": pfi_steady_b[0],
                            "inv_steady_bytes": i_steady_b[0],
                            "post_inv_fwd_steady_bytes": pif_steady_b[0],
                            "fwd_warmup_bytes": f_first_b[0] - f_steady_b[0],
                            "post_fwd_inv_warmup_bytes": pfi_first_b[0] - pfi_steady_b[0],
                            "inv_warmup_bytes": i_first_b[0] - i_steady_b[0],
                            "post_inv_fwd_warmup_bytes": pif_first_b[0] - pif_steady_b[0],
                        },
                    )
                )
            else:
                if (
                    any(v > max_local_first for v in f_first)
                    or any(v > max_local_first for v in i_first)
                    or any(v > max_local_first for v in pfi_first)
                    or any(v > max_local_first for v in pif_first)
                    or (
                        max_local_first == 0
                        and (
                            any(f_first_b)
                            or any(i_first_b)
                            or any(pfi_first_b)
                            or any(pif_first_b)
                        )
                    )
                ):
                    failures.append(
                        f"{label} local first-call allocation regression {cell_key}: "
                        f"fwd_first={f_first} ({f_first_b} B), inv_first={i_first} ({i_first_b} B), "
                        f"post_fwd_inv={pfi_first} ({pfi_first_b} B), post_inv_fwd={pif_first} ({pif_first_b} B)"
                    )
                if (
                    any(v > max_local_steady for v in f_steady)
                    or any(v > max_local_steady for v in pfi_steady)
                    or any(v > max_local_steady for v in i_steady)
                    or any(v > max_local_steady for v in pif_steady)
                    or (
                        max_local_steady == 0
                        and (
                            any(f_steady_b)
                            or any(pfi_steady_b)
                            or any(i_steady_b)
                            or any(pif_steady_b)
                        )
                    )
                ):
                    failures.append(
                        f"{label} local steady-state allocation regression {cell_key}: "
                        f"fwd_steady={f_steady} ({f_steady_b} B), post_fwd_inv_steady={pfi_steady} ({pfi_steady_b} B), "
                        f"inv_steady={i_steady} ({i_steady_b} B), post_inv_fwd_steady={pif_steady} ({pif_steady_b} B)"
                    )
        else:
            for r in range(ranks):
                if abs(f_first[r] - f_steady[r]) > max_dist_warmup or (
                    max_dist_warmup == 0 and f_first_b[r] != f_steady_b[r]
                ):
                    failures.append(
                        f"{label} distributed forward-first warmup allocation regression {cell_key} rank {r}: "
                        f"first={f_first[r]} ({f_first_b[r]} B) vs steady={f_steady[r]} ({f_steady_b[r]} B)"
                    )
                if abs(pfi_first[r] - pfi_steady[r]) > max_dist_warmup or (
                    max_dist_warmup == 0 and pfi_first_b[r] != pfi_steady_b[r]
                ):
                    failures.append(
                        f"{label} distributed post-forward inverse warmup regression {cell_key} rank {r}: "
                        f"first={pfi_first[r]} ({pfi_first_b[r]} B) vs steady={pfi_steady[r]} ({pfi_steady_b[r]} B)"
                    )
                if (
                    inv_indep
                    and i_first is not None
                    and i_first_b is not None
                    and (
                        abs(i_first[r] - i_steady[r]) > max_dist_warmup
                        or (max_dist_warmup == 0 and i_first_b[r] != i_steady_b[r])
                    )
                ):
                    failures.append(
                        f"{label} distributed inverse-first warmup allocation regression {cell_key} rank {r}: "
                        f"first={i_first[r]} ({i_first_b[r]} B) vs steady={i_steady[r]} ({i_steady_b[r]} B)"
                    )
                if (
                    inv_indep
                    and pif_first is not None
                    and pif_steady is not None
                    and pif_first_b is not None
                    and pif_steady_b is not None
                    and (
                        abs(pif_first[r] - pif_steady[r]) > max_dist_warmup
                        or (max_dist_warmup == 0 and pif_first_b[r] != pif_steady_b[r])
                    )
                ):
                    failures.append(
                        f"{label} distributed post-inverse forward warmup regression {cell_key} rank {r}: "
                        f"first={pif_first[r]} ({pif_first_b[r]} B) vs steady={pif_steady[r]} ({pif_steady_b[r]} B)"
                    )
            group_key = (parts[0], parts[1], parts[2], parts[3], parts[7], parts[8], parts[9])
            shape_tag = f"{parts[4]}x{parts[5]}x{parts[6]}"
            dist_shape_groups.setdefault(group_key, []).append(
                (
                    shape_tag,
                    f_steady,
                    pfi_steady,
                    i_steady,
                    eff_pif_steady,
                    nt_fwd,
                    nt_pfi,
                    nt_inv,
                    nt_pif,
                    f_steady_b,
                    pfi_steady_b,
                    i_steady_b,
                    eff_pif_steady_b,
                )
            )

    if not is_t0_commit:
        call_keys = (
            "fwd_steady",
            "post_fwd_inv_steady",
            "inv_steady",
            "post_inv_fwd_steady",
            "fwd_warmup",
            "post_fwd_inv_warmup",
            "inv_warmup",
            "post_inv_fwd_warmup",
        )
        byte_keys = tuple(f"{k}_bytes" for k in call_keys)
        for group_key in sorted((required_nd_groups or set()) | set(local_nd_shape_groups)):
            l_entries = local_nd_shape_groups.get(group_key, [])
            if len(l_entries) < 2:
                failures.append(
                    f"{label} local ND shape-scaling check requires at least 2 active shapes for {group_key}, "
                    f"got {[e[0] for e in l_entries]}"
                )
                continue
            bad_series: list[str] = []
            for k in call_keys:
                vals = [e[1][k] for e in l_entries]
                if (max(vals) - min(vals)) > max_local_nd_scale:
                    bad_series.append(f"{k}={vals}")
            for k in byte_keys:
                bvals = [e[1][k] for e in l_entries]
                if (max(bvals) - min(bvals)) > 0:
                    bad_series.append(f"{k}={bvals}")
            if bad_series:
                failures.append(
                    f"{label} local ND shape-scaling allocation regression {group_key}: "
                    + ", ".join(bad_series)
                )

    for group_key, entries in sorted(dist_shape_groups.items()):
        if multi_shape_dist_groups and group_key in multi_shape_dist_groups and len(entries) < 2:
            failures.append(
                f"{label} distributed shape-scaling check requires at least 2 active shapes for "
                f"partially active multi-shape group {group_key}, got {[e[0] for e in entries]}"
            )
            continue
        if len(entries) > 1:
            ranks = int(group_key[6])
            for r in range(ranks):
                series = [[e[idx][r] for e in entries] for idx in range(1, 9)]
                bseries = [[e[idx][r] for e in entries] for idx in range(9, 13)]
                if any((max(s) - min(s)) > max_dist_shape_scale for s in series) or (
                    max_dist_shape_scale == 0 and any((max(bs) - min(bs)) > 0 for bs in bseries)
                ):
                    failures.append(
                        f"{label} distributed shape-scaling allocation regression {group_key} rank {r}: "
                        f"total_fwd={series[0]} ({bseries[0]} B), total_pfi={series[1]} ({bseries[1]} B), "
                        f"total_inv={series[2]} ({bseries[2]} B), total_pif={series[3]} ({bseries[3]} B), "
                        f"non_transport_fwd={series[4]}, non_transport_pfi={series[5]}, "
                        f"non_transport_inv={series[6]}, non_transport_pif={series[7]}"
                    )

    return failures, parsed


def collect_post_run_busy_retries(
    label: str,
    run_dir: pathlib.Path,
    manifest: dict,
    gates_meta: dict,
    *,
    evidence_blobs: dict[str, bytes] | None = None,
    skip_timed: bool = False,
) -> list[str]:
    guard_names = sorted(
        {
            *(str(g) for g in ((manifest.get("guards") or {}).get("logs") or [])),
            *(str(g) for g in (gates_meta.get("guard_logs") or [])),
        }
    )
    violations: list[str] = []
    for gname in guard_names:
        if skip_timed and TIMED_GUARD_RE.fullmatch(gname):
            continue  # set-median suites: a busy timed set is an outlier set (check_noise)
        if _is_busy_retry(_guard_text(label, run_dir, gname, evidence_blobs)):
            violations.append(
                f"{label} guard {gname}: post-run CPU busy violation triggered selective set retry"
            )
    return violations


def evaluate(
    gates_yaml: pathlib.Path,
    baseline_dir: pathlib.Path,
    candidate_dir: pathlib.Path,
    baseline_gates_path: pathlib.Path,
    candidate_gates_path: pathlib.Path,
    allow_newly_skipped: list[str] | None = None,
    repo_root: pathlib.Path | None = None,
    *,
    trusted_gates_ref: str | None = None,
    trusted_main_ref: str | None = None,
    trusted_active_t0_ref: str | None = None,
    require_current_active_t0: bool = True,
    gates_config_override: dict | None = None,
    out_baseline_blobs: dict[str, bytes] | None = None,
    out_baseline_optional_blobs: dict[str, bytes | None] | None = None,
    out_candidate_blobs: dict[str, bytes] | None = None,
    out_candidate_optional_blobs: dict[str, bytes | None] | None = None,
    out_pairing_ledger_snapshot: dict[str, object] | None = None,
) -> tuple[int, list[str]]:
    try:
        return _evaluate_impl(
            gates_yaml,
            baseline_dir,
            candidate_dir,
            baseline_gates_path,
            candidate_gates_path,
            allow_newly_skipped=allow_newly_skipped,
            repo_root=repo_root,
            trusted_gates_ref=trusted_gates_ref,
            trusted_main_ref=trusted_main_ref,
            trusted_active_t0_ref=trusted_active_t0_ref,
            require_current_active_t0=require_current_active_t0,
            gates_config_override=gates_config_override,
            out_baseline_blobs=out_baseline_blobs,
            out_baseline_optional_blobs=out_baseline_optional_blobs,
            out_candidate_blobs=out_candidate_blobs,
            out_candidate_optional_blobs=out_candidate_optional_blobs,
            out_pairing_ledger_snapshot=out_pairing_ledger_snapshot,
        )
    except Exception as exc:  # noqa: BLE001
        if _is_transient_checker_error(exc):
            return 3, [f"checker execution error: {exc}", "VERDICT: ERROR"]
        return 1, [f"validation error: {exc}", "VERDICT: FAIL"]


def _evaluate_impl(
    gates_yaml: pathlib.Path,
    baseline_dir: pathlib.Path,
    candidate_dir: pathlib.Path,
    baseline_gates_path: pathlib.Path,
    candidate_gates_path: pathlib.Path,
    allow_newly_skipped: list[str] | None = None,
    repo_root: pathlib.Path | None = None,
    *,
    trusted_gates_ref: str | None = None,
    trusted_main_ref: str | None = None,
    trusted_active_t0_ref: str | None = None,
    require_current_active_t0: bool = True,
    gates_config_override: dict | None = None,
    out_baseline_blobs: dict[str, bytes] | None = None,
    out_baseline_optional_blobs: dict[str, bytes | None] | None = None,
    out_candidate_blobs: dict[str, bytes] | None = None,
    out_candidate_optional_blobs: dict[str, bytes | None] | None = None,
    out_pairing_ledger_snapshot: dict[str, object] | None = None,
) -> tuple[int, list[str]]:
    try:
        reject_symlinks_along_path(gates_yaml)
        for p_chk in (baseline_dir, candidate_dir, baseline_gates_path, candidate_gates_path):
            reject_symlinks_along_path(p_chk)
            if os.path.lexists(p_chk) and os.path.isdir(p_chk):
                reject_symlinks_in_subtree(p_chk)
        pinned_base_dir = baseline_dir.resolve()
        pinned_cand_dir = candidate_dir.resolve()
        pinned_base_gates = baseline_gates_path.resolve()
        pinned_cand_gates = candidate_gates_path.resolve()
        is_self_check = (
            pinned_cand_dir == pinned_base_dir and pinned_cand_gates == pinned_base_gates
        )
        root = (repo_root or gates_yaml.resolve().parent.parent).resolve()
        reject_git_symlinks_in_protected_trees(root)
        if gates_config_override is not None and trusted_gates_ref is None:
            cfg = copy.deepcopy(gates_config_override)
            cfg_src = str(gates_yaml)
        else:
            cfg, cfg_src = load_gates_config_dict(
                gates_yaml, root, trusted_gates_ref=trusted_gates_ref
            )
        expected_t0_sha, noise_cfg, thresh = validate_gates_config(cfg, cfg_src)
        validate_inplace_policy_family_names(
            cfg, cfg_src, root, trusted_gates_ref=trusted_gates_ref
        )
        approved_suite_shas = parse_approved_suite_sha256(cfg, cfg_src)
        active_t0_baselines = parse_active_t0_baselines(cfg, cfg_src)
        min_prime_ms = declared_minimum_priming_ms(
            root, trusted_gates_ref=trusted_gates_ref, thresh=thresh
        )
        max_paired_age_hours = float(thresh.get("max_paired_baseline_age_hours", 72.0))
        validated_waivers = load_waiver_patterns(None, allow_newly_skipped)
        waiver_patterns = [re.compile(pat) for pat in validated_waivers]

        base_evidence_blobs: dict[str, bytes] = {}
        base_manifest, base_sets, base_status, base_verify_allocs = load_run_dir(
            "baseline",
            pinned_base_dir,
            root,
            approved_suite_shas=approved_suite_shas,
            min_prime_ms_override=min_prime_ms,
            out_evidence_blobs=base_evidence_blobs,
        )
        try:
            raw_base_gates_bytes = _read_regular_bytes_nofollow(pinned_base_gates)
        except FileNotFoundError as exc:
            raise ValueError(f"missing baseline gates JSON: {pinned_base_gates}") from exc
        except OSError as exc:
            raise ValueError(
                f"unreadable or non-regular baseline gates JSON {pinned_base_gates}: {exc}"
            ) from exc
        base_lib_cm = str((base_manifest.get("library") or {}).get("commit") or "")
        base_is_t0 = base_lib_cm == expected_t0_sha
        base_inplace_req_indep = inplace_families_requiring_independent_inv_first(
            thresh,
            cfg_src,
            library_commit=base_lib_cm,
            expected_t0_sha=expected_t0_sha,
            repo_root=root,
            run_dir=pinned_base_dir,
            manifest=base_manifest,
            gates_path=pinned_base_gates,
            gates_bytes_override=raw_base_gates_bytes,
            trusted_gates_ref=trusted_gates_ref,
            trusted_main_ref=trusted_main_ref,
        )
        cand_verified_blobs: dict[str, object] = {}
        base_gmeta, base_gates = load_and_verify_gates_file(
            "baseline",
            pinned_base_dir,
            pinned_base_gates,
            base_manifest,
            base_status,
            is_t0_commit=base_is_t0,
            inplace_require_indep_families=base_inplace_req_indep,
            out_verified_blobs=cand_verified_blobs if is_self_check else None,
            out_evidence_blobs=base_evidence_blobs,
            gates_bytes_override=raw_base_gates_bytes,
        )
        # Only a byte-identical historical T0 self-check can use the old noise rule.
        data_root = root / "data" / "results"
        if is_self_check and base_is_t0 and pinned_base_dir.is_relative_to(data_root):
            run_key = pinned_base_dir.relative_to(data_root).as_posix()
            legacy_digest = noise_cfg.get("legacy_two_set_local_t0", {}).get(run_key)
            if legacy_digest is not None:
                if compute_t0_evidence_sha256(pinned_base_dir, preloaded_blobs=base_evidence_blobs) != legacy_digest:
                    raise ValueError(f"{pinned_base_dir}: legacy two-set T0 evidence digest mismatch")
                noise_cfg = {**noise_cfg, "set_median_suites": {}}
        if is_self_check:
            cand_manifest = base_manifest
            cand_sets = base_sets
            cand_status = base_status
            cand_verify_allocs = base_verify_allocs
            cand_lib_cm = base_lib_cm
            cand_is_t0_pre = base_is_t0
            cand_inplace_req_indep = base_inplace_req_indep
            cand_gmeta = base_gmeta
            cand_gates = base_gates
            cand_evidence_blobs = dict(base_evidence_blobs)
        else:
            cand_evidence_blobs = {}
            cand_manifest, cand_sets, cand_status, cand_verify_allocs = load_run_dir(
                "candidate",
                pinned_cand_dir,
                root,
                approved_suite_shas=approved_suite_shas,
                min_prime_ms_override=min_prime_ms,
                out_evidence_blobs=cand_evidence_blobs,
            )
            try:
                raw_cand_gates_bytes = _read_regular_bytes_nofollow(pinned_cand_gates)
            except FileNotFoundError as exc:
                raise ValueError(f"missing candidate gates JSON: {pinned_cand_gates}") from exc
            except OSError as exc:
                raise ValueError(
                    f"unreadable or non-regular candidate gates JSON {pinned_cand_gates}: {exc}"
                ) from exc
            cand_lib_cm = str((cand_manifest.get("library") or {}).get("commit") or "")
            cand_is_t0_pre = cand_lib_cm == expected_t0_sha
            cand_inplace_req_indep = inplace_families_requiring_independent_inv_first(
                thresh,
                cfg_src,
                library_commit=cand_lib_cm,
                expected_t0_sha=expected_t0_sha,
                repo_root=root,
                run_dir=pinned_cand_dir,
                manifest=cand_manifest,
                gates_path=pinned_cand_gates,
                gates_bytes_override=raw_cand_gates_bytes,
                trusted_gates_ref=trusted_gates_ref,
                trusted_main_ref=trusted_main_ref,
            )
            cand_gmeta, cand_gates = load_and_verify_gates_file(
                "candidate",
                pinned_cand_dir,
                pinned_cand_gates,
                cand_manifest,
                cand_status,
                is_t0_commit=cand_is_t0_pre,
                inplace_require_indep_families=cand_inplace_req_indep,
                out_verified_blobs=cand_verified_blobs,
                out_evidence_blobs=cand_evidence_blobs,
                gates_bytes_override=raw_cand_gates_bytes,
            )

        cand_pin_file = pinned_cand_dir / "t0_baseline.txt"
        raw_cand_pin_bytes: bytes | None = None
        raw_cand_pin_txt: str | None = None
        try:
            raw_cand_pin_bytes = _read_regular_bytes_nofollow(cand_pin_file)
            raw_cand_pin_txt = raw_cand_pin_bytes.decode("utf-8", errors="strict")
        except FileNotFoundError:
            raw_cand_pin_bytes = None
            raw_cand_pin_txt = None
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(
                f"{cand_pin_file}: unreadable or non-regular t0_baseline.txt pin ({exc})"
            ) from exc
        if raw_cand_pin_bytes is not None:
            cand_evidence_blobs["t0_baseline.txt"] = raw_cand_pin_bytes
        cand_optional_blobs: dict[str, bytes | None] = {
            "t0_baseline.txt": raw_cand_pin_bytes,
            "suite.yaml": cand_evidence_blobs.get("suite.yaml"),
        }

        pairing_ledger_snap: dict[str, object] = {}
        if not cand_is_t0_pre:
            if raw_cand_pin_txt is None:
                raise ValueError(
                    f"{pinned_cand_dir}: non-T0 candidate run is missing pre-measurement t0_baseline.txt pin "
                    "(record candidates with scripts/record_run.py so T0 and its evidence digest are fixed before measurement)"
                )
            pinned_dir, pinned_ev_sha, pinned_reg_commit = resolve_pinned_t0_baseline(
                root,
                pinned_cand_dir,
                cand_manifest,
                launcher_bytes_override=cand_verified_blobs.get("launcher_bytes"),  # type: ignore[arg-type]
                binfo_text_override=cand_verified_blobs.get("binfo_text"),  # type: ignore[arg-type]
                t0_pin_text_override=raw_cand_pin_txt,
                baseline_dir_for_blobs=pinned_base_dir,
                baseline_gates_path_for_blobs=pinned_base_gates,
                baseline_blobs_override=base_evidence_blobs,
                active_t0_baselines=active_t0_baselines,
                trusted_gates_ref=trusted_gates_ref,
                trusted_main_ref=trusted_main_ref,
                trusted_active_t0_ref=trusted_active_t0_ref,
                require_current_active_t0=require_current_active_t0,
                out_ledger_snapshot=pairing_ledger_snap,
            )
            pinned_dir_resolved = pinned_dir.resolve()
            if pinned_base_dir != pinned_dir_resolved:
                raise ValueError(
                    f"candidate {candidate_dir} is pinned to T0 baseline {pinned_dir} via "
                    f"t0_baseline.txt, got baseline {baseline_dir}"
                )
            if pinned_base_gates != (pinned_dir_resolved / "gates.json"):
                raise ValueError(
                    f"candidate {candidate_dir} is pinned to T0 gates {pinned_dir / 'gates.json'} "
                    f"via t0_baseline.txt, got {baseline_gates_path}"
                )
            if (
                cand_gmeta.get("t0_baseline_run") != pinned_dir_resolved.name
                or cand_gmeta.get("t0_baseline_evidence_sha256") != pinned_ev_sha
                or cand_gmeta.get("t0_registration_commit") != pinned_reg_commit
            ):
                raise ValueError(
                    f"candidate {candidate_dir} gates.json t0_baseline_* / t0_registration_commit "
                    f"({cand_gmeta.get('t0_baseline_run')!r}, {cand_gmeta.get('t0_baseline_evidence_sha256')!r}, "
                    f"{cand_gmeta.get('t0_registration_commit')!r}) "
                    f"!= pre-measurement pin ({pinned_dir_resolved.name!r}, {pinned_ev_sha!r}, {pinned_reg_commit!r})"
                )
        if out_baseline_blobs is not None:
            out_baseline_blobs.clear()
            out_baseline_blobs.update(base_evidence_blobs)
        if out_baseline_optional_blobs is not None:
            out_baseline_optional_blobs.clear()
            out_baseline_optional_blobs["suite.yaml"] = base_evidence_blobs.get("suite.yaml")
        if out_candidate_blobs is not None:
            out_candidate_blobs.clear()
            out_candidate_blobs.update(cand_evidence_blobs)
        if out_candidate_optional_blobs is not None:
            out_candidate_optional_blobs.clear()
            out_candidate_optional_blobs.update(cand_optional_blobs)
        if out_pairing_ledger_snapshot is not None:
            out_pairing_ledger_snapshot.clear()
            out_pairing_ledger_snapshot.update(pairing_ledger_snap)
    except Exception as exc:  # noqa: BLE001
        if _is_transient_checker_error(exc):
            return 3, [f"checker execution error: {exc}", "VERDICT: ERROR"]
        return 1, [f"validation error: {exc}", "VERDICT: FAIL"]

    comp_errs = check_comparability(
        base_manifest,
        cand_manifest,
        base_gmeta,
        cand_gmeta,
        expected_t0_sha,
        max_paired_age_hours,
        repo_root=root,
    )
    set_median_rule = set_median_min_sets(noise_cfg, cand_manifest) is not None
    max_rel = float(noise_cfg["max_relative_half_iqr"])
    try:
        base_busy = busy_retry_sets("baseline", pinned_base_dir, base_manifest, base_evidence_blobs)
        cand_busy = (
            base_busy
            if pinned_cand_dir == pinned_base_dir
            else busy_retry_sets("candidate", pinned_cand_dir, cand_manifest, cand_evidence_blobs)
        )
    except Exception as exc:  # noqa: BLE001
        if _is_transient_checker_error(exc):
            return 3, [f"checker execution error: {exc}", "VERDICT: ERROR"]
        return 1, [f"validation error: {exc}", "VERDICT: FAIL"]
    comp_errs.extend(
        check_set_medians_file("baseline", pinned_base_dir, base_manifest, base_sets, noise_cfg, base_busy)
    )
    if pinned_cand_dir != pinned_base_dir:
        comp_errs.extend(
            check_set_medians_file(
                "candidate", pinned_cand_dir, cand_manifest, cand_sets, noise_cfg, cand_busy
            )
        )
    if comp_errs:
        return 1, [*comp_errs, "VERDICT: FAIL"]

    noisy: list[str] = []
    try:
        noisy.extend(check_noise("baseline", base_manifest, base_sets, noise_cfg, base_busy))
        noisy.extend(check_noise("candidate", cand_manifest, cand_sets, noise_cfg, cand_busy))
        if set_median_rule and pinned_cand_dir != pinned_base_dir:
            # Repeated outliers are a property of the cell, not of the run (pencil-benchmark#2).
            for key in sorted(set(base_sets) & set(cand_sets)):
                if cell_outliers(key, base_sets[key], base_busy, max_rel) and cell_outliers(
                    key, cand_sets[key], cand_busy, max_rel
                ):
                    noisy.append(f"repeated outlier cell {canonical_key(key)}: outlier sets in both baseline and candidate")
        if noise_cfg.get("disqualify_on_post_run_busy_retry") is True:
            skip_timed_busy = set_median_rule and cand_manifest["suite_id"] != "pencil-local"
            noisy.extend(
                collect_post_run_busy_retries(
                    "baseline",
                    pinned_base_dir,
                    base_manifest,
                    base_gmeta,
                    evidence_blobs=base_evidence_blobs,
                    skip_timed=skip_timed_busy,
                )
            )
            if pinned_cand_dir != pinned_base_dir:
                noisy.extend(
                    collect_post_run_busy_retries(
                        "candidate",
                        pinned_cand_dir,
                        cand_manifest,
                        cand_gmeta,
                        evidence_blobs=cand_evidence_blobs,
                        skip_timed=skip_timed_busy,
                    )
                )
    except Exception as exc:  # noqa: BLE001
        if not _is_transient_checker_error(exc):
            return 1, [f"noise gate configuration/sample error: {exc}", "VERDICT: FAIL"]
        if not noisy:  # a noisy finding made before the transient fault is already certain
            return 3, [f"checker execution error: {exc}", "VERDICT: ERROR"]
    if noisy:
        return 2, [*noisy, f"disqualified {len(noisy)} noisy cell check(s)", "VERDICT: INCONCLUSIVE"]

    failures: list[str] = []

    for key in sorted(set(base_status) & set(cand_status)):
        if base_status[key] == "ok" and cand_status[key] != "ok":
            key_text = canonical_key(key)
            if not any(p.search(key_text) for p in waiver_patterns):
                failures.append(f"newly skipped cell without waiver: {key_text}")

    allow_dist_increase = bool(thresh["allow_distributed_steady_alloc_increase"])
    max_mem_ratio = float(thresh["max_peak_rust_live_bytes_ratio"])

    nd_cand_families = {str(x) for x in (thresh.get("local_nd_candidate_families") or [])}
    base_nd_groups = {
        (p[0], p[1], p[2], p[3], p[7], p[8], p[9])
        for ck in base_gates
        for p in [ck.split("/")]
        if len(p) == 10 and p[0].startswith("local-") and p[1] in nd_cand_families
    }

    def multi_shape_dist_of(status_map: dict[tuple[str, ...], str]) -> set[tuple[str, ...]]:
        counts: dict[tuple[str, ...], int] = {}
        for dc in status_map:
            if not dc[0].startswith("local-"):
                gk = (dc[0], dc[1], dc[2], dc[3], dc[7], dc[8], dc[9])
                counts[gk] = counts.get(gk, 0) + 1
        return {gk for gk, cnt in counts.items() if cnt >= 2}

    base_multi_dist = multi_shape_dist_of(base_status)
    cand_multi_dist = multi_shape_dist_of(cand_status)

    base_alloc_errs, base_parsed = check_intrinsic_allocations(
        "baseline",
        base_gates,
        thresh,
        is_t0_commit=True,
        multi_shape_dist_groups=base_multi_dist,
    )
    failures.extend(base_alloc_errs)
    failures.extend(
        check_verify_local_allocations(
            "baseline", base_verify_allocs, thresh, is_t0_commit=True
        )
    )
    if pinned_cand_dir == pinned_base_dir and pinned_cand_gates == pinned_base_gates:
        cand_parsed = base_parsed
    else:
        cand_is_t0 = (cand_manifest.get("library") or {}).get("commit") == expected_t0_sha
        req_nd = None if cand_is_t0 else base_nd_groups
        cand_alloc_errs, cand_parsed = check_intrinsic_allocations(
            "candidate",
            cand_gates,
            thresh,
            is_t0_commit=cand_is_t0,
            is_e2=cand_gmeta.get("build_measured_api") == "tenferro-e2",
            inplace_require_indep_families=cand_inplace_req_indep,
            required_nd_groups=req_nd,
            multi_shape_dist_groups=cand_multi_dist,
        )
        failures.extend(cand_alloc_errs)
        failures.extend(
            check_verify_local_allocations(
                "candidate",
                cand_verify_allocs,
                thresh,
                is_t0_commit=cand_is_t0,
                required_nd_groups=req_nd,
            )
        )

    calibrated_peaks = e0_fft_calibrated_peaks(
        thresh.get("e0_fft_memory_calibration"), root, trusted_gates_ref,
        base_manifest, cand_manifest, cand_gmeta, base_gates, cand_gates,
    )
    for cell_key in sorted(set(base_parsed) & set(cand_parsed)):
        parts = cell_key.split("/")
        ranks = int(parts[9])
        is_local = parts[0].startswith("local-")
        (
            bf,
            bpfi,
            bi,
            bpif,
            bf_b,
            bpfi_b,
            bi_b,
            bpif_b,
            b_nt_f,
            b_nt_pfi,
            b_nt_i,
            b_nt_pif,
            b_bytes,
            b_inv_indep,
            b_peak_effective,
        ) = base_parsed[cell_key]
        (
            cf,
            cpfi,
            ci,
            cpif,
            cf_b,
            cpfi_b,
            ci_b,
            cpif_b,
            c_nt_f,
            c_nt_pfi,
            c_nt_i,
            c_nt_pif,
            c_bytes,
            c_inv_indep,
            c_peak_effective,
        ) = cand_parsed[cell_key]

        if b_inv_indep and not c_inv_indep:
            failures.append(
                f"independent inverse-first measurement dropped in candidate: {cell_key}"
            )

        if not is_local and not allow_dist_increase:
            for r in range(ranks):
                if (
                    c_nt_f[r] > b_nt_f[r]
                    or c_nt_pfi[r] > b_nt_pfi[r]
                    or c_nt_i[r] > b_nt_i[r]
                    or c_nt_pif[r] > b_nt_pif[r]
                ):
                    failures.append(
                        f"distributed non-transport (local-stage/preflight) allocation increase "
                        f"{cell_key} rank {r}: fwd={c_nt_f[r]} (T0 {b_nt_f[r]}), "
                        f"pfi={c_nt_pfi[r]} (T0 {b_nt_pfi[r]}), inv={c_nt_i[r]} (T0 {b_nt_i[r]}), "
                        f"pif={c_nt_pif[r]} (T0 {b_nt_pif[r]})"
                    )
                if cf[r] > bf[r] or cpfi[r] > bpfi[r] or ci[r] > bi[r] or cpif[r] > bpif[r]:
                    failures.append(
                        f"distributed total steady allocation increase {cell_key} rank {r}: "
                        f"fwd={cf[r]} (T0 {bf[r]}), pfi={cpfi[r]} (T0 {bpfi[r]}), "
                        f"inv={ci[r]} (T0 {bi[r]}), pif={cpif[r]} (T0 {bpif[r]})"
                    )
                if (
                    cf_b[r] > bf_b[r]
                    or cpfi_b[r] > bpfi_b[r]
                    or ci_b[r] > bi_b[r]
                    or cpif_b[r] > bpif_b[r]
                ):
                    failures.append(
                        f"distributed total steady requested-byte increase {cell_key} rank {r}: "
                        f"fwd={cf_b[r]} B (T0 {bf_b[r]} B), pfi={cpfi_b[r]} B (T0 {bpfi_b[r]} B), "
                        f"inv={ci_b[r]} B (T0 {bi_b[r]} B), pif={cpif_b[r]} B (T0 {bpif_b[r]} B)"
                    )

        c_peak_effective = calibrated_peaks.get(cell_key, c_peak_effective)
        if c_peak_effective > max_mem_ratio * b_peak_effective:
            ratio = (
                math.inf
                if b_peak_effective == 0
                else (c_peak_effective / b_peak_effective)
            )
            failures.append(
                f"peak live-byte regression {cell_key}: {c_peak_effective} B vs T0 "
                f"{b_peak_effective} B ({ratio:.4f}x > {max_mem_ratio:.2f}x) "
                f"[raw candidate {c_bytes} B vs T0 {b_bytes} B]"
            )

    max_rt_ratio = float(thresh["max_median_runtime_ratio"])
    tiny_regimes = set(thresh.get("tiny_edge_regimes") or [])
    tiny_slack_ms = float(thresh["tiny_cell_abs_slack_ms"])

    for key in sorted(set(base_sets) & set(cand_sets)):
        base_med = cell_runtime_ms(
            base_sets[key], cell_outliers(key, base_sets[key], base_busy, max_rel) if set_median_rule else None
        )
        cand_med = cell_runtime_ms(
            cand_sets[key], cell_outliers(key, cand_sets[key], cand_busy, max_rel) if set_median_rule else None
        )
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

    lines = [
        f"checked {len(cand_sets)} timed cell(s) and {len(cand_gates)} gate cell(s) against T0 {expected_t0_sha[:12]}",
    ]
    if calibrated_peaks:
        lines.append(f"applied trusted E0 FFT memory calibration to {len(calibrated_peaks)} cells; raw peaks retained")
    return 0, [*lines, "VERDICT: PASS"]


def compute_t0_evidence_sha256(
    t0_dir: pathlib.Path, *, preloaded_blobs: dict[str, bytes] | None = None
) -> str:
    manifest_path = t0_dir / "run.yaml"
    gates_path = t0_dir / "gates.json"
    if preloaded_blobs is not None:
        if "run.yaml" not in preloaded_blobs or "gates.json" not in preloaded_blobs:
            raise ValueError(f"cannot hash incomplete T0 baseline snapshot {t0_dir}")
        raw_manifest = preloaded_blobs["run.yaml"]
        raw_gates = preloaded_blobs["gates.json"]
    else:
        try:
            raw_manifest = _read_regular_bytes_nofollow(manifest_path)
            raw_gates = _read_regular_bytes_nofollow(gates_path)
        except FileNotFoundError as exc:
            raise ValueError(
                f"cannot hash incomplete T0 baseline directory {t0_dir}"
            ) from exc
        except OSError as exc:
            raise ValueError(
                f"unreadable or non-regular T0 manifest/gates in {t0_dir}: {exc}"
            ) from exc
    manifest = yaml.safe_load(raw_manifest.decode("utf-8", errors="strict"))
    gates_payload = json.loads(raw_gates.decode("utf-8", errors="strict"))
    if not isinstance(manifest, dict) or not isinstance(gates_payload, dict):
        raise ValueError(f"malformed run.yaml or gates.json in T0 baseline {t0_dir}")

    required_names: set[str] = {
        "run.yaml",
        "gates.json",
        "binary-info.txt",
        "pbench-launch",
        "Cargo.lock.resolved",
        "cpu-policies.json",
    }
    for csv_list_key in ("verification_files", "result_files"):
        for fname in manifest.get(csv_list_key) or []:
            s = str(fname)
            required_names.add(s)
            required_names.add(f"{s}.affinity")
    for gname in ((manifest.get("guards") or {}).get("logs") or []):
        required_names.add(str(gname))
    for ggname in (gates_payload.get("guard_logs") or []):
        required_names.add(str(ggname))
    if preloaded_blobs is not None:
        if "suite.yaml" in preloaded_blobs:
            required_names.add("suite.yaml")
    else:
        suite_cand = t0_dir / "suite.yaml"
        try:
            _read_regular_bytes_nofollow(suite_cand)
            required_names.add("suite.yaml")
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise ValueError(
                f"unreadable or non-regular suite.yaml in T0 baseline {t0_dir}: {exc}"
            ) from exc

    digest = hashlib.sha256()
    for name in sorted(required_names):
        if pathlib.Path(name).name != name or name in ("", ".", ".."):
            raise ValueError(f"invalid evidence filename {name!r} in T0 baseline {t0_dir}")
        if preloaded_blobs is not None:
            if name not in preloaded_blobs:
                raise ValueError(
                    f"missing required evidence file {t0_dir / name} in preloaded T0 baseline snapshot"
                )
            raw = preloaded_blobs[name]
        else:
            fpath = t0_dir / name
            try:
                raw = _read_regular_bytes_nofollow(fpath)
            except FileNotFoundError as exc:
                raise ValueError(
                    f"missing required evidence file {fpath} in T0 baseline {t0_dir}"
                ) from exc
            except OSError as exc:
                raise ValueError(
                    f"unreadable or non-regular evidence file {fpath} in T0 baseline {t0_dir}: {exc}"
                ) from exc
        digest.update(name.encode("utf-8") + b"\0" + str(len(raw)).encode("ascii") + b"\0")
        digest.update(raw + b"\0")
    return digest.hexdigest()


def format_t0_baseline_pin(
    t0_dir: pathlib.Path,
    registration_commit: str | None = None,
    *,
    precomputed_evidence_sha256: str | None = None,
) -> str:
    resolved = t0_dir.resolve()
    if not is_valid_t0_run_dir_name(resolved.name):
        raise ValueError(
            f"T0 baseline directory name {resolved.name!r} must match ^[A-Za-z0-9._-]+$"
        )
    if precomputed_evidence_sha256 is not None:
        if not re.fullmatch(r"[0-9a-f]{64}", precomputed_evidence_sha256):
            raise ValueError(
                f"invalid 64-hex precomputed T0 evidence SHA-256 {precomputed_evidence_sha256!r}"
            )
        ev_sha = precomputed_evidence_sha256
    else:
        ev_sha = compute_t0_evidence_sha256(resolved)
    if registration_commit is not None:
        if not re.fullmatch(r"[0-9a-f]{40}", registration_commit):
            raise ValueError(
                f"invalid 40-hex T0 registration commit {registration_commit!r}"
            )
        return f"{resolved.name} {ev_sha} {registration_commit}\n"
    return f"{resolved.name} {ev_sha}\n"


def _read_regular_bytes_nofollow(path: pathlib.Path) -> bytes:
    open_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(str(path), open_flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, f"{path} is not a regular file")
        chunks: list[bytes] = []
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _read_regular_utf8_nofollow(path: pathlib.Path) -> str:
    return _read_regular_bytes_nofollow(path).decode("utf-8", errors="strict")


def parse_t0_baseline_pin(
    pin_file: pathlib.Path, *, raw_text_override: str | None = None
) -> tuple[str, str, str | None]:
    if raw_text_override is not None:
        raw = raw_text_override.strip()
    else:
        try:
            raw = _read_regular_utf8_nofollow(pin_file).strip()
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(f"{pin_file}: unreadable or non-regular T0 pin ({exc})") from exc
    parts = raw.split()
    if len(parts) not in (2, 3):
        raise ValueError(
            f"{pin_file}: expected '<t0_dir_name> <64-hex-t0-evidence-sha256> [<40-hex-t0-registration-commit>]', got {raw!r}"
        )
    pin_name, pin_sha = parts[0], parts[1]
    pin_reg_commit = parts[2] if len(parts) == 3 else None
    if not is_valid_t0_run_dir_name(pin_name):
        raise ValueError(
            f"{pin_file}: invalid pinned T0 baseline directory name {pin_name!r} (must match ^[A-Za-z0-9._-]+$)"
        )
    if not re.fullmatch(r"[0-9a-f]{64}", pin_sha):
        raise ValueError(
            f"{pin_file}: invalid 64-hex pinned T0 evidence SHA-256 {pin_sha!r}"
        )
    if pin_reg_commit is not None and not re.fullmatch(r"[0-9a-f]{40}", pin_reg_commit):
        raise ValueError(
            f"{pin_file}: invalid 40-hex pinned T0 registration commit {pin_reg_commit!r}"
        )
    return pin_name, pin_sha, pin_reg_commit


def first_parent_commits(repo_root: pathlib.Path, ref: str) -> list[str]:
    proc = _run_subprocess_checked(
        ["git", "-C", str(repo_root), "rev-list", "--first-parent", ref],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ValueError(
            f"cannot resolve first-parent git history of {ref!r} in {repo_root}: {proc.stderr.strip()}"
        )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def commit_committer_timestamp(repo_root: pathlib.Path, commit_sha: str) -> datetime.datetime:
    proc = _run_subprocess_checked(
        ["git", "-C", str(repo_root), "show", "-s", "--format=%cI", commit_sha],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise ValueError(
            f"cannot read committer timestamp for {commit_sha} in {repo_root}"
        )
    return parse_aware_iso_timestamp(
        f"t0_registration_commit {commit_sha[:12]}", proc.stdout.strip()
    )


def active_t0_entry_at_commit(
    repo_root: pathlib.Path,
    commit_sha: str,
    profile: str,
    suite_id: str,
) -> tuple[str, str] | None:
    proc = _run_subprocess_checked(
        ["git", "-C", str(repo_root), "show", f"{commit_sha}:benchmarks/t0-gates.yaml"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    try:
        doc = yaml.safe_load(proc.stdout)
        if not isinstance(doc, dict):
            return None
        act = parse_active_t0_baselines(
            doc, pathlib.Path(f"{commit_sha}:benchmarks/t0-gates.yaml")
        )
    except Exception as exc:  # noqa: BLE001
        if _is_transient_checker_error(exc):
            raise
        return None
    return act.get((profile, suite_id))


def find_active_t0_registration_commit(
    repo_root: pathlib.Path,
    ref: str,
    profile: str,
    suite_id: str,
    t0_name: str,
    t0_ev_sha: str,
) -> tuple[str, datetime.datetime]:
    fp_commits = first_parent_commits(repo_root, ref)
    if not fp_commits:
        raise ValueError(f"empty first-parent history for {ref!r} in {repo_root}")
    want = (t0_name, t0_ev_sha)
    if active_t0_entry_at_commit(repo_root, fp_commits[0], profile, suite_id) != want:
        raise ValueError(
            f"{ref}:benchmarks/t0-gates.yaml active_t0_baselines[{profile!r}][{suite_id!r}] "
            f"is not pre-committed as ({t0_name!r}, {t0_ev_sha!r})"
        )
    reg_commit = fp_commits[0]
    for anc in fp_commits[1:]:
        if active_t0_entry_at_commit(repo_root, anc, profile, suite_id) == want:
            reg_commit = anc
        else:
            break
    return reg_commit, commit_committer_timestamp(repo_root, reg_commit)


ALLOWED_MAIN_REF_NAMES = (
    "origin/main",
    "refs/remotes/origin/main",
    "main",
    "refs/heads/main",
)


def resolve_trusted_main_ref(
    repo_root: pathlib.Path,
    trusted_main_ref: str | None = None,
) -> str:
    canonical_fq: str | None = None
    canonical_sha: str | None = None
    for candidate_fq in ("refs/remotes/origin/main", "refs/heads/main"):
        sproc = _run_subprocess_checked(
            ["git", "-C", str(repo_root), "show-ref", "--verify", "-s", candidate_fq],
            capture_output=True,
            text=True,
            check=False,
        )
        sha = sproc.stdout.strip()
        if sproc.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", sha):
            cproc = _run_subprocess_checked(
                ["git", "-C", str(repo_root), "rev-parse", "--verify", "--quiet", f"{sha}^{{commit}}"],
                capture_output=True,
                text=True,
                check=False,
            )
            if cproc.returncode == 0 and cproc.stdout.strip() == sha:
                canonical_fq = candidate_fq
                canonical_sha = sha
                break
    if canonical_fq is None or canonical_sha is None:
        raise ValueError(
            f"cannot resolve trusted main branch (refs/remotes/origin/main or refs/heads/main) in {repo_root}"
        )
    if trusted_main_ref is None:
        return canonical_sha

    ref = trusted_main_ref.strip()
    if not ref:
        raise ValueError("trusted_main_ref must not be empty")
    if ref in ("origin/main", "refs/remotes/origin/main"):
        if canonical_fq != "refs/remotes/origin/main":
            raise ValueError(
                f"cannot resolve trusted_main_ref {ref!r} (refs/remotes/origin/main missing) in {repo_root}"
            )
        return canonical_sha
    if ref in ("main", "refs/heads/main"):
        lproc = _run_subprocess_checked(
            ["git", "-C", str(repo_root), "show-ref", "--verify", "-s", "refs/heads/main"],
            capture_output=True,
            text=True,
            check=False,
        )
        local_sha = lproc.stdout.strip()
        if lproc.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}", local_sha):
            raise ValueError(
                f"cannot resolve trusted_main_ref {ref!r} (refs/heads/main missing) in {repo_root}"
            )
        if local_sha != canonical_sha:
            raise ValueError(
                f"trusted_main_ref {ref!r} ({local_sha[:12]}) differs from canonical {canonical_fq} "
                f"({canonical_sha[:12]}) in {repo_root}"
            )
        return canonical_sha
    if re.fullmatch(r"[0-9a-f]{40}", ref):
        if ref == canonical_sha:
            return canonical_sha
        raise ValueError(
            f"trusted_main_ref commit {ref} does not match canonical {canonical_fq} ({canonical_sha})"
        )
    raise ValueError(
        f"trusted_main_ref={ref!r} is not permitted; registration authority must be canonical main "
        "(origin/main or main)"
    )


def resolve_pinned_main_policy_ref(
    repo_root: pathlib.Path,
    policy_ref: str | None = None,
    *,
    trusted_main_ref: str | None = None,
) -> str:
    canonical_main_sha = resolve_trusted_main_ref(repo_root, trusted_main_ref)
    if policy_ref is None:
        return canonical_main_sha
    ref = policy_ref.strip()
    if not ref:
        raise ValueError("trusted_active_t0_ref must not be empty")
    if ref in ALLOWED_MAIN_REF_NAMES:
        return resolve_trusted_main_ref(repo_root, ref)
    if re.fullmatch(r"[0-9a-f]{40}", ref):
        if ref in set(first_parent_commits(repo_root, canonical_main_sha)):
            return ref
        raise ValueError(
            f"pinned active-T0 policy commit {ref} is not on the first-parent lineage of "
            f"trusted main ({canonical_main_sha[:12]}) in {repo_root}"
        )
    raise ValueError(
        f"trusted_active_t0_ref={ref!r} is not permitted; must be canonical main or a 40-hex commit on main's first-parent lineage"
    )


def select_pr_pinned_main_ref(
    repo_root: pathlib.Path,
    *,
    base_ref: str,
    pr_base_sha: str,
    pr_head_sha: str | None = None,
    trusted_main_ref: str | None = None,
) -> str:
    bref = base_ref.strip()
    if not bref:
        raise ValueError("empty pull_request base_ref")
    bsha = pr_base_sha.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", bsha):
        raise ValueError(
            f"pull_request event requires 40-hex pull_request.base.sha, got {pr_base_sha!r}"
        )
    h_raw = (pr_head_sha or "").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", h_raw):
        raise ValueError(
            f"pull_request event requires 40-hex pull_request.head.sha, got {pr_head_sha!r}"
        )
    if bref == "main":
        return resolve_pinned_main_policy_ref(
            repo_root, bsha, trusted_main_ref=trusted_main_ref
        )
    main_tip_sha = resolve_trusted_main_ref(repo_root, trusted_main_ref)
    cand_refs = [
        resolve_git_branch_or_commit_ref(repo_root, bsha),
        resolve_git_branch_or_commit_ref(repo_root, h_raw),
    ]
    ancestors_union: set[str] = set()
    for cref in cand_refs:
        rproc = _run_subprocess_checked(
            ["git", "-C", str(repo_root), "rev-list", cref],
            capture_output=True,
            text=True,
            check=False,
        )
        if rproc.returncode != 0:
            raise ValueError(f"cannot list git ancestors of {cref} in {repo_root}")
        ancestors_union.update(
            line.strip() for line in rproc.stdout.splitlines() if line.strip()
        )
    for fp_sha in first_parent_commits(repo_root, main_tip_sha):
        if fp_sha in ancestors_union:
            return fp_sha
    raise ValueError(
        f"pull_request ({bref}: base={cand_refs[0][:12]}, head={cand_refs[-1][:12]}) "
        f"shares no common ancestor with first-parent history of trusted main ({main_tip_sha[:12]})"
    )


def load_active_t0_from_main_ref(
    repo_root: pathlib.Path,
    gates_yaml: pathlib.Path,
    *,
    trusted_main_ref: str | None = None,
    trusted_active_t0_ref: str | None = None,
) -> tuple[str, dict[tuple[str, str], tuple[str, str]]]:
    policy_main_sha = resolve_pinned_main_policy_ref(
        repo_root, trusted_active_t0_ref, trusted_main_ref=trusted_main_ref
    )
    main_cfg, main_src = load_gates_config_dict(
        gates_yaml, repo_root, trusted_gates_ref=policy_main_sha
    )
    return policy_main_sha, parse_active_t0_baselines(main_cfg, main_src)


def verify_t0_registration_commit(
    repo_root: pathlib.Path,
    pin_file: pathlib.Path,
    pin_reg_commit: str,
    profile: str,
    suite_id: str,
    pin_name: str,
    expected_ev_sha: str,
    *,
    cand_harness_commit: str | None = None,
    cand_harness_dirty: object = None,
    trusted_main_ref: str | None = None,
) -> datetime.datetime:
    main_ref = resolve_trusted_main_ref(repo_root, trusted_main_ref)
    fp_commits = first_parent_commits(repo_root, main_ref)
    try:
        fp_idx = fp_commits.index(pin_reg_commit)
    except ValueError as exc:
        raise ValueError(
            f"{pin_file}: t0_registration_commit {pin_reg_commit} is not on the first-parent "
            f"lineage of trusted main ref {main_ref!r} (land the T0 baseline PR on main before measuring candidates)"
        ) from exc

    want_entry = (pin_name, expected_ev_sha)
    got_entry = active_t0_entry_at_commit(repo_root, pin_reg_commit, profile, suite_id)
    if got_entry != want_entry:
        raise ValueError(
            f"{pin_file}: {pin_reg_commit}:benchmarks/t0-gates.yaml active_t0_baselines[{profile!r}][{suite_id!r}] "
            f"= {got_entry!r} != {want_entry!r}"
        )
    if fp_idx + 1 < len(fp_commits):
        parent_entry = active_t0_entry_at_commit(
            repo_root, fp_commits[fp_idx + 1], profile, suite_id
        )
        if parent_entry == want_entry:
            raise ValueError(
                f"{pin_file}: t0_registration_commit {pin_reg_commit} did not activate "
                f"({pin_name!r}, {expected_ev_sha[:12]}...) on {main_ref!r}; first parent "
                f"{fp_commits[fp_idx + 1][:12]} already held that active_t0_baselines entry"
            )

    if (
        not isinstance(cand_harness_commit, str)
        or not re.fullmatch(r"[0-9a-f]{40}", cand_harness_commit)
        or cand_harness_dirty is not False
    ):
        raise ValueError(
            f"{pin_file}: candidate run.yaml requires clean 40-hex harness.commit "
            f"(got commit={cand_harness_commit!r}, dirty={cand_harness_dirty!r})"
        )
    reach_proc = _run_subprocess_checked(
        [
            "git",
            "-C",
            str(repo_root),
            "merge-base",
            "--is-ancestor",
            pin_reg_commit,
            cand_harness_commit,
        ],
        capture_output=True,
        check=False,
    )
    if reach_proc.returncode != 0:
        raise ValueError(
            f"{pin_file}: t0_registration_commit {pin_reg_commit} is not an ancestor of "
            f"candidate harness.commit {cand_harness_commit} (checkout/rebase onto main's T0 "
            "registration commit before measuring the candidate)"
        )
    return commit_committer_timestamp(repo_root, pin_reg_commit)


PREMEASUREMENT_LEDGER_FILENAME = "premeasurement-pairings.jsonl"


def verify_premeasurement_pairing_witnesses(
    candidate_dir: pathlib.Path,
    cand_manifest: dict,
    pin_name: str,
    expected_ev_sha: str,
    *,
    launcher_override: pathlib.Path | None = None,
    launcher_bytes_override: bytes | None = None,
    binfo_text_override: str | None = None,
    t0_completed_timestamp: object = None,
    pin_reg_commit: str | None = None,
    reg_commit_timestamp: datetime.datetime | None = None,
    ledger_bytes_override: bytes | None = None,
    out_ledger_snapshot: dict[str, object] | None = None,
    t0_sha: str | None = None,
    has_git: bool = False,
) -> None:
    cand_resolved = candidate_dir.resolve()
    cand_commit = str((cand_manifest.get("library") or {}).get("commit") or "")
    want_bin_sha = str((cand_manifest.get("binary") or {}).get("sha256") or "")
    cand_ts = parse_aware_iso_timestamp("candidate", cand_manifest.get("timestamp"))

    launcher_path = (
        launcher_override.resolve()
        if launcher_override is not None
        else (cand_resolved / "pbench-launch")
    )
    if launcher_bytes_override is not None:
        raw_launcher_bytes = launcher_bytes_override
    else:
        try:
            raw_launcher_bytes = _read_regular_bytes_nofollow(launcher_path)
        except FileNotFoundError as exc:
            raise ValueError(
                f"candidate {candidate_dir}: missing launcher {launcher_path}"
            ) from exc
        except OSError as exc:
            raise ValueError(
                f"candidate {candidate_dir}: unreadable or non-regular launcher {launcher_path}: {exc}"
            ) from exc
    if hashlib.sha256(raw_launcher_bytes).hexdigest() != want_bin_sha:
        raise ValueError(
            f"candidate {candidate_dir}: launcher {launcher_path} SHA-256 != run.yaml binary.sha256"
        )
    launcher_txt = raw_launcher_bytes.decode("utf-8", errors="replace")
    if (
        f'EXPECTED_T0_RUN="{pin_name}"' not in launcher_txt
        or f'EXPECTED_T0_EVIDENCE_SHA="{expected_ev_sha}"' not in launcher_txt
    ):
        raise ValueError(
            f"candidate {candidate_dir}: launcher {launcher_path} does not embed pre-measurement "
            f"EXPECTED_T0_RUN={pin_name!r} / EXPECTED_T0_EVIDENCE_SHA={expected_ev_sha!r}"
        )
    if pin_reg_commit is not None:
        if f'EXPECTED_T0_REG_COMMIT="{pin_reg_commit}"' not in launcher_txt:
            raise ValueError(
                f"candidate {candidate_dir}: launcher {launcher_path} does not embed pre-measurement "
                f"EXPECTED_T0_REG_COMMIT={pin_reg_commit!r}"
            )
    elif (
        'EXPECTED_T0_REG_COMMIT="' in launcher_txt
        and 'EXPECTED_T0_REG_COMMIT=""' not in launcher_txt
    ):
        raise ValueError(
            f"candidate {candidate_dir}: launcher {launcher_path} embeds EXPECTED_T0_REG_COMMIT "
            "missing from t0_baseline.txt"
        )

    binfo_path = cand_resolved / "binary-info.txt"
    if binfo_text_override is not None:
        raw_binfo_txt = binfo_text_override
    else:
        try:
            raw_binfo_txt = _read_regular_utf8_nofollow(binfo_path)
        except FileNotFoundError as exc:
            raise ValueError(f"candidate {candidate_dir}: missing timed {binfo_path}") from exc
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(
                f"candidate {candidate_dir}: unreadable or non-regular {binfo_path}: {exc}"
            ) from exc
    binfo_kv: dict[str, str] = {}
    for line in raw_binfo_txt.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            binfo_kv[k.strip()] = v.strip()
    if (
        binfo_kv.get("t0.baseline_run") != pin_name
        or binfo_kv.get("t0.baseline_evidence_sha256") != expected_ev_sha
        or binfo_kv.get("t0.registration_commit") != pin_reg_commit
    ):
        raise ValueError(
            f"candidate {candidate_dir}: timed binary-info.txt t0.* "
            f"({binfo_kv.get('t0.baseline_run')!r}, {binfo_kv.get('t0.baseline_evidence_sha256')!r}, "
            f"{binfo_kv.get('t0.registration_commit')!r}) "
            f"!= ({pin_name!r}, {expected_ev_sha!r}, {pin_reg_commit!r})"
        )

    raw_ledger_path = pathlib.Path(os.path.abspath(str(candidate_dir))) .parent / PREMEASUREMENT_LEDGER_FILENAME
    reject_symlinks_along_path(raw_ledger_path)
    ledger_path = cand_resolved.parent / PREMEASUREMENT_LEDGER_FILENAME
    if ledger_bytes_override is not None:
        raw_ledger_bytes = ledger_bytes_override
        try:
            raw_ledger_txt = raw_ledger_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"candidate {candidate_dir}: unreadable or non-UTF-8 pairing ledger {ledger_path}: {exc}"
            ) from exc
    else:
        try:
            raw_ledger_bytes = _read_regular_bytes_nofollow(ledger_path)
            raw_ledger_txt = raw_ledger_bytes.decode("utf-8", errors="strict")
        except FileNotFoundError as exc:
            raise ValueError(
                f"candidate {candidate_dir}: missing suite-level pre-measurement pairing ledger {ledger_path}"
            ) from exc
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(
                f"candidate {candidate_dir}: unreadable or non-regular pairing ledger {ledger_path}: {exc}"
            ) from exc
    if out_ledger_snapshot is not None:
        out_ledger_snapshot["raw_ledger_path"] = raw_ledger_path
        out_ledger_snapshot["ledger_path"] = ledger_path
        out_ledger_snapshot["ledger_bytes"] = raw_ledger_bytes
        out_ledger_snapshot["pin_name"] = pin_name
        out_ledger_snapshot["expected_ev_sha"] = expected_ev_sha
        out_ledger_snapshot["pin_reg_commit"] = pin_reg_commit
        out_ledger_snapshot["t0_completed_timestamp"] = t0_completed_timestamp
        out_ledger_snapshot["reg_commit_timestamp"] = reg_commit_timestamp
        out_ledger_snapshot["launcher_bytes"] = raw_launcher_bytes
        out_ledger_snapshot["binfo_text"] = raw_binfo_txt
        out_ledger_snapshot["t0_sha"] = t0_sha
        out_ledger_snapshot["has_git"] = has_git
    validate_pairing_ledger_state_machine(
        ledger_path,
        raw_ledger_bytes,
        t0_sha=t0_sha,
        has_git=has_git,
        check_disqualified_dirs_absent=False,
    )
    rows: list[tuple[int, dict]] = []
    for idx, raw_line in enumerate(raw_ledger_txt.splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            obj = json.loads(raw_line)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"{ledger_path}:{idx}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{ledger_path}:{idx}: expected JSON object")
        rows.append((idx, obj))

    completed_matches = [
        (idx, obj)
        for idx, obj in rows
        if obj.get("phase") == "completed" and obj.get("candidate_run") == cand_resolved.name
    ]
    if len(completed_matches) != 1:
        raise ValueError(
            f"{ledger_path}: expected exactly 1 completed pre-measurement pairing entry for "
            f"{cand_resolved.name!r}, found {len(completed_matches)}"
        )
    comp_idx, comp_row = completed_matches[0]
    intent_id = comp_row.get("intent_id")
    if not isinstance(intent_id, str) or not intent_id:
        raise ValueError(f"{ledger_path}:{comp_idx}: missing intent_id")
    started_matches = [
        (idx, obj)
        for idx, obj in rows
        if obj.get("phase") == "started" and obj.get("intent_id") == intent_id
    ]
    aborted_matches = [
        (idx, obj)
        for idx, obj in rows
        if obj.get("phase") == "aborted" and obj.get("intent_id") == intent_id
    ]
    disqualified_matches = [
        (idx, obj)
        for idx, obj in rows
        if obj.get("phase") == "disqualified"
        and (obj.get("intent_id") == intent_id or obj.get("candidate_run") == cand_resolved.name)
    ]
    if len(started_matches) != 1 or aborted_matches or disqualified_matches:
        raise ValueError(
            f"{ledger_path}: invalid or disqualified lifecycle for intent_id={intent_id!r} "
            f"(started={len(started_matches)}, aborted={len(aborted_matches)}, "
            f"disqualified={len(disqualified_matches)})"
        )
    start_idx, start_row = started_matches[0]
    if start_idx >= comp_idx:
        raise ValueError(
            f"{ledger_path}: started entry (line {start_idx}) must precede completed entry (line {comp_idx})"
        )
    start_ts = parse_aware_iso_timestamp(f"{ledger_path}:{start_idx}", start_row.get("recorded_at"))
    comp_ts = parse_aware_iso_timestamp(f"{ledger_path}:{comp_idx}", comp_row.get("completed_at"))
    if comp_ts < start_ts or comp_ts != cand_ts:
        raise ValueError(
            f"{ledger_path}:{comp_idx}: completed_at ({comp_row.get('completed_at')}) must be "
            f">= started recorded_at ({start_row.get('recorded_at')}) and equal candidate run.yaml "
            f"timestamp ({cand_manifest.get('timestamp')})"
        )
    if t0_completed_timestamp is not None:
        t0_ts = parse_aware_iso_timestamp("baseline", t0_completed_timestamp)
        if start_ts < t0_ts:
            raise ValueError(
                f"{ledger_path}:{start_idx}: pre-measurement record ({start_row.get('recorded_at')}) "
                f"precedes T0 completion timestamp ({t0_completed_timestamp})"
            )
        if reg_commit_timestamp is not None and reg_commit_timestamp < t0_ts.replace(microsecond=0):
            raise ValueError(
                f"t0_registration_commit timestamp ({reg_commit_timestamp.isoformat()}) "
                f"precedes T0 completion timestamp ({t0_completed_timestamp})"
            )
    if reg_commit_timestamp is not None and start_ts < reg_commit_timestamp:
        raise ValueError(
            f"{ledger_path}:{start_idx}: candidate pre-measurement record ({start_row.get('recorded_at')}) "
            f"precedes T0 registration commit timestamp on main ({reg_commit_timestamp.isoformat()}); "
            "land the T0 registration PR on main before measuring candidates"
        )
    if start_ts > cand_ts:
        raise ValueError(
            f"{ledger_path}:{start_idx}: pre-measurement record ({start_row.get('recorded_at')}) "
            f"is after candidate timestamp ({cand_manifest.get('timestamp')})"
        )
    if (
        start_row.get("candidate_commit") != cand_commit
        or comp_row.get("candidate_commit") != cand_commit
        or start_row.get("t0_run") != pin_name
        or comp_row.get("t0_run") != pin_name
        or start_row.get("t0_evidence_sha256") != expected_ev_sha
        or comp_row.get("t0_evidence_sha256") != expected_ev_sha
        or start_row.get("t0_registration_commit") != pin_reg_commit
        or comp_row.get("t0_registration_commit") != pin_reg_commit
        or comp_row.get("binary_sha256") != want_bin_sha
    ):
        raise ValueError(
            f"{ledger_path}: pre-measurement ledger entry for {cand_resolved.name!r} "
            "does not match candidate commit, binary.sha256, or pinned T0 baseline"
        )


def resolve_pinned_t0_baseline(
    repo_root: pathlib.Path,
    candidate_dir: pathlib.Path,
    cand_manifest: dict,
    *,
    launcher_override: pathlib.Path | None = None,
    launcher_bytes_override: bytes | None = None,
    binfo_text_override: str | None = None,
    t0_pin_text_override: str | None = None,
    baseline_dir_for_blobs: pathlib.Path | None = None,
    baseline_gates_path_for_blobs: pathlib.Path | None = None,
    baseline_blobs_override: dict[str, bytes] | None = None,
    active_t0_baselines: dict[tuple[str, str], tuple[str, str]] | None = None,
    trusted_gates_ref: str | None = None,
    trusted_main_ref: str | None = None,
    trusted_active_t0_ref: str | None = None,
    require_current_active_t0: bool = True,
    ledger_bytes_override: bytes | None = None,
    out_ledger_snapshot: dict[str, object] | None = None,
) -> tuple[pathlib.Path, str, str | None]:
    pin_file = candidate_dir / "t0_baseline.txt"
    if t0_pin_text_override is None:
        try:
            raw_pin_txt = _read_regular_utf8_nofollow(pin_file)
        except FileNotFoundError as exc:
            raise ValueError(
                f"{candidate_dir}: non-T0 candidate run is missing pre-measurement t0_baseline.txt pin "
                "(record candidates with scripts/record_run.py so T0 and its evidence digest are fixed before measurement)"
            ) from exc
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(
                f"{pin_file}: unreadable or non-regular t0_baseline.txt pin ({exc})"
            ) from exc
    else:
        raw_pin_txt = t0_pin_text_override
    pin_name, expected_ev_sha, pin_reg_commit = parse_t0_baseline_pin(
        pin_file, raw_text_override=raw_pin_txt
    )
    profile = str(cand_manifest.get("target_profile") or "")
    suite_id = str(cand_manifest.get("suite_id") or "")
    has_git = (repo_root / ".git").exists()
    if has_git and pin_reg_commit is None:
        raise ValueError(
            f"{pin_file}: git-backed repository requires 3rd token <40-hex-t0-registration-commit> "
            "(record candidates via scripts/record_run.py after landing T0 on main)"
        )
    eff_active_t0 = active_t0_baselines
    if has_git:
        eff_policy_main_ref = trusted_active_t0_ref
        if (
            eff_policy_main_ref is None
            and trusted_gates_ref is not None
            and re.fullmatch(r"[0-9a-f]{40}", trusted_gates_ref.strip())
        ):
            canonical_main_sha = resolve_trusted_main_ref(repo_root, trusted_main_ref)
            cand_gsha = trusted_gates_ref.strip()
            if cand_gsha in set(first_parent_commits(repo_root, canonical_main_sha)):
                eff_policy_main_ref = cand_gsha
        _, eff_active_t0 = load_active_t0_from_main_ref(
            repo_root,
            repo_root / "benchmarks" / "t0-gates.yaml",
            trusted_main_ref=trusted_main_ref,
            trusted_active_t0_ref=eff_policy_main_ref,
        )
    if eff_active_t0 is not None and (require_current_active_t0 or not has_git):
        if (profile, suite_id) not in eff_active_t0:
            raise ValueError(
                f"{candidate_dir}: trusted main t0-gates.yaml active_t0_baselines has no pre-committed "
                f"T0 baseline for ({profile!r}, {suite_id!r}); land the T0 baseline PR on main first"
            )
        auth_name, auth_ev_sha = eff_active_t0[(profile, suite_id)]
        if (pin_name, expected_ev_sha) != (auth_name, auth_ev_sha):
            raise ValueError(
                f"{pin_file}: pinned T0 ({pin_name!r}, {expected_ev_sha!r}) does not match "
                f"pre-committed trusted main active_t0_baselines[{profile!r}][{suite_id!r}] "
                f"({auth_name!r}, {auth_ev_sha!r})"
            )
    reg_commit_ts: datetime.datetime | None = None
    if has_git and pin_reg_commit is not None:
        cand_h = cand_manifest.get("harness") or {}
        reg_commit_ts = verify_t0_registration_commit(
            repo_root,
            pin_file,
            pin_reg_commit,
            profile,
            suite_id,
            pin_name,
            expected_ev_sha,
            cand_harness_commit=cand_h.get("commit"),
            cand_harness_dirty=cand_h.get("dirty"),
            trusted_main_ref=trusted_main_ref,
        )
    suite_dir = (repo_root / "data" / "results" / profile / suite_id).resolve()
    cand_resolved = candidate_dir.resolve()
    if cand_resolved.parent == suite_dir:
        pinned_dir = suite_dir / pin_name
    elif (suite_dir / pin_name / "run.yaml").is_file():
        pinned_dir = suite_dir / pin_name
    else:
        pinned_dir = cand_resolved.parent / pin_name
    pinned_dir_resolved = pinned_dir.resolve()
    if baseline_blobs_override is not None:
        if baseline_dir_for_blobs is None or baseline_dir_for_blobs != pinned_dir_resolved:
            raise ValueError(
                f"candidate {candidate_dir} is pinned to T0 baseline {pinned_dir} via "
                f"t0_baseline.txt, got baseline {baseline_dir_for_blobs}"
            )
        if (
            baseline_gates_path_for_blobs is not None
            and baseline_gates_path_for_blobs != (pinned_dir_resolved / "gates.json")
        ):
            raise ValueError(
                f"candidate {candidate_dir} is pinned to T0 gates {pinned_dir / 'gates.json'} "
                f"via t0_baseline.txt, got {baseline_gates_path_for_blobs}"
            )
        if "run.yaml" not in baseline_blobs_override:
            raise ValueError(f"{pin_file}: pinned T0 baseline run not found at {pinned_dir}")
        t0_manifest_txt = baseline_blobs_override["run.yaml"].decode(
            "utf-8", errors="strict"
        )
    else:
        try:
            t0_manifest_txt = _read_regular_utf8_nofollow(pinned_dir / "run.yaml")
        except FileNotFoundError as exc:
            raise ValueError(
                f"{pin_file}: pinned T0 baseline run not found at {pinned_dir}"
            ) from exc
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(
                f"{pin_file}: unreadable or non-regular T0 manifest {pinned_dir / 'run.yaml'}: {exc}"
            ) from exc
    t0_manifest = yaml.safe_load(t0_manifest_txt)
    t0_completed_ts = t0_manifest.get("timestamp") if isinstance(t0_manifest, dict) else None
    t0_lib_sha = (
        str((t0_manifest.get("library") or {}).get("commit") or "")
        if isinstance(t0_manifest, dict)
        else None
    )
    verify_premeasurement_pairing_witnesses(
        candidate_dir,
        cand_manifest,
        pin_name,
        expected_ev_sha,
        launcher_override=launcher_override,
        launcher_bytes_override=launcher_bytes_override,
        binfo_text_override=binfo_text_override,
        t0_completed_timestamp=t0_completed_ts,
        pin_reg_commit=pin_reg_commit,
        reg_commit_timestamp=reg_commit_ts,
        ledger_bytes_override=ledger_bytes_override,
        out_ledger_snapshot=out_ledger_snapshot,
        t0_sha=t0_lib_sha or None,
        has_git=has_git,
    )
    actual_ev_sha = compute_t0_evidence_sha256(
        pinned_dir,
        preloaded_blobs=baseline_blobs_override,
    )
    if actual_ev_sha != expected_ev_sha:
        raise ValueError(
            f"{pin_file}: pinned T0 baseline {pinned_dir} evidence SHA-256 {actual_ev_sha} "
            f"!= pre-measurement pinned {expected_ev_sha}"
        )
    return pinned_dir, expected_ev_sha, pin_reg_commit


def is_comparable_pre_candidate_t0(
    repo_root: pathlib.Path,
    gates_yaml: pathlib.Path,
    baseline_dir: pathlib.Path,
    candidate_dir: pathlib.Path,
    candidate_gates_path: pathlib.Path | None = None,
) -> bool:
    try:
        cfg = yaml.safe_load(_read_regular_utf8_nofollow(gates_yaml))
        t0_sha, _, thresh = validate_gates_config(cfg, gates_yaml)
        approved_shas = parse_approved_suite_sha256(cfg, gates_yaml)
        max_age = float(thresh.get("max_paired_baseline_age_hours", 72.0))
        base_manifest, _, base_status, _ = load_run_dir(
            "baseline", baseline_dir, repo_root, approved_suite_shas=approved_shas
        )
        cand_manifest, _, cand_status, _ = load_run_dir(
            "candidate", candidate_dir, repo_root, approved_suite_shas=approved_shas
        )
        base_gmeta, _ = load_and_verify_gates_file(
            "baseline",
            baseline_dir,
            baseline_dir / "gates.json",
            base_manifest,
            base_status,
            is_t0_commit=(base_manifest.get("library") or {}).get("commit") == t0_sha,
        )
        cand_gpath = (
            candidate_gates_path if candidate_gates_path is not None else (candidate_dir / "gates.json")
        )
        cand_gmeta, _ = load_and_verify_gates_file(
            "candidate",
            candidate_dir,
            cand_gpath,
            cand_manifest,
            cand_status,
            is_t0_commit=(cand_manifest.get("library") or {}).get("commit") == t0_sha,
        )
        return not check_comparability(
            base_manifest,
            cand_manifest,
            base_gmeta,
            cand_gmeta,
            t0_sha,
            max_age,
            repo_root=repo_root,
        )
    except Exception as exc:  # noqa: BLE001
        if _is_transient_checker_error(exc):
            raise
        return False


def find_t0_baseline_run(
    repo_root: pathlib.Path,
    profile: str,
    suite_id: str,
    t0_sha: str,
    *,
    candidate_timestamp: object = None,
    candidate_manifest: dict | None = None,
    candidate_gmeta: dict | None = None,
    gates_yaml: pathlib.Path | None = None,
    max_age_hours: float = 72.0,
) -> pathlib.Path | None:
    approved_shas: dict[str, set[str]] = {}
    if gates_yaml is not None:
        try:
            gcfg = yaml.safe_load(_read_regular_utf8_nofollow(gates_yaml))
            if isinstance(gcfg, dict):
                approved_shas = parse_approved_suite_sha256(gcfg, gates_yaml)
        except Exception as exc:  # noqa: BLE001
            if _is_transient_checker_error(exc):
                raise
            approved_shas = {}
    suite_dir = repo_root / "data" / "results" / profile / suite_id
    if not suite_dir.is_dir():
        return None
    cand_dt: datetime.datetime | None = None
    if candidate_timestamp is not None:
        try:
            cand_dt = parse_aware_iso_timestamp("candidate", candidate_timestamp)
        except ValueError:
            cand_dt = None

    all_matches: list[tuple[datetime.datetime, str, pathlib.Path]] = []
    pre_candidate_matches: list[tuple[datetime.datetime, str, pathlib.Path]] = []
    compat_matches: list[tuple[datetime.datetime, str, pathlib.Path]] = []
    for mpath in sorted(suite_dir.glob("*/run.yaml")):
        try:
            data = yaml.safe_load(_read_regular_utf8_nofollow(mpath))
        except Exception as exc:  # noqa: BLE001
            if _is_transient_checker_error(exc):
                raise
            continue
        if not isinstance(data, dict):
            continue
        lib_info = data.get("library")
        if not isinstance(lib_info, dict):
            continue
        if lib_info.get("commit") == t0_sha and lib_info.get("dirty") is False:
            try:
                ts_dt = parse_aware_iso_timestamp("baseline", data.get("timestamp"))
            except ValueError:
                continue
            item = (ts_dt, str(data.get("timestamp")), mpath.parent)
            all_matches.append(item)
            if cand_dt is None or ts_dt <= cand_dt:
                pre_candidate_matches.append(item)
            if isinstance(candidate_manifest, dict) and isinstance(candidate_gmeta, dict):
                gpath = mpath.parent / "gates.json"
                if gpath.is_file():
                    try:
                        base_manifest, _, base_status, _ = load_run_dir(
                            "baseline",
                            mpath.parent,
                            repo_root,
                            approved_suite_shas=approved_shas,
                        )
                        base_gmeta, _ = load_and_verify_gates_file(
                            "baseline", mpath.parent, gpath, base_manifest, base_status
                        )
                        comp_errs = check_comparability(
                            base_manifest,
                            candidate_manifest,
                            base_gmeta,
                            candidate_gmeta,
                            t0_sha,
                            max_age_hours,
                            repo_root=repo_root,
                        )
                        if not comp_errs:
                            compat_matches.append(item)
                    except Exception as exc:  # noqa: BLE001
                        if _is_transient_checker_error(exc):
                            raise
                        continue
    if not all_matches:
        return None
    if compat_matches:
        compat_matches.sort(key=lambda item: (item[0], item[1], item[2].name))
        return compat_matches[-1][2]
    if pre_candidate_matches:
        pre_candidate_matches.sort(key=lambda item: (item[0], item[1], item[2].name))
        return pre_candidate_matches[-1][2]
    all_matches.sort(key=lambda item: (item[0], item[1], item[2].name))
    return all_matches[0][2]


def resolve_t0_baseline_run(
    repo_root: pathlib.Path,
    candidate_dir: pathlib.Path,
    gates_yaml: pathlib.Path,
    *,
    require_pinned: bool = True,
    candidate_gates_path: pathlib.Path | None = None,
    cand_manifest_override: dict | None = None,
    trusted_gates_ref: str | None = None,
    trusted_main_ref: str | None = None,
    trusted_active_t0_ref: str | None = None,
    require_current_active_t0: bool = True,
) -> pathlib.Path | None:
    try:
        cfg, cfg_src = load_gates_config_dict(
            gates_yaml, repo_root, trusted_gates_ref=trusted_gates_ref
        )
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"invalid gates YAML {gates_yaml}: {exc}") from exc
    t0_sha, _, thresh = validate_gates_config(cfg, cfg_src)
    active_t0_baselines = parse_active_t0_baselines(cfg, cfg_src)
    max_age = float(thresh.get("max_paired_baseline_age_hours", 72.0))
    cand_manifest_path = candidate_dir / "run.yaml"
    if cand_manifest_override is not None:
        cand_manifest = cand_manifest_override
    else:
        try:
            raw_cm_txt = _read_regular_utf8_nofollow(cand_manifest_path)
        except FileNotFoundError as exc:
            raise ValueError(f"missing manifest: {cand_manifest_path}") from exc
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(
                f"unreadable or non-regular manifest {cand_manifest_path}: {exc}"
            ) from exc
        try:
            cand_manifest = yaml.safe_load(raw_cm_txt)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"invalid manifest YAML {cand_manifest_path}: {exc}") from exc
    if not isinstance(cand_manifest, dict):
        raise ValueError(f"{cand_manifest_path}: expected YAML mapping")
    lib_info = cand_manifest.get("library")
    if isinstance(lib_info, dict) and lib_info.get("commit") == t0_sha:
        return candidate_dir

    pin_file = candidate_dir / "t0_baseline.txt"
    raw_pin_override: str | None = None
    try:
        raw_pin_override = _read_regular_utf8_nofollow(pin_file)
    except FileNotFoundError:
        raw_pin_override = None
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"{pin_file}: unreadable or non-regular t0_baseline.txt pin ({exc})"
        ) from exc
    if raw_pin_override is not None or require_pinned:
        pinned_dir, _, _ = resolve_pinned_t0_baseline(
            repo_root,
            candidate_dir,
            cand_manifest,
            t0_pin_text_override=raw_pin_override,
            active_t0_baselines=active_t0_baselines,
            trusted_gates_ref=trusted_gates_ref,
            trusted_main_ref=trusted_main_ref,
            trusted_active_t0_ref=trusted_active_t0_ref,
            require_current_active_t0=require_current_active_t0,
        )
        return pinned_dir

    profile = str(cand_manifest.get("target_profile") or "")
    suite_id = str(cand_manifest.get("suite_id") or "")
    cand_gpath = (
        candidate_gates_path if candidate_gates_path is not None else (candidate_dir / "gates.json")
    )
    try:
        raw_cg_txt = _read_regular_utf8_nofollow(cand_gpath)
    except FileNotFoundError as exc:
        raise ValueError(f"missing candidate gates JSON: {cand_gpath}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"unreadable or non-regular candidate gates JSON {cand_gpath}: {exc}"
        ) from exc
    try:
        raw_cg = json.loads(raw_cg_txt)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"invalid candidate gates JSON {cand_gpath}: {exc}") from exc
    if not isinstance(raw_cg, dict):
        raise ValueError(f"{cand_gpath}: expected JSON object")
    cand_gmeta = raw_cg
    return find_t0_baseline_run(
        repo_root,
        profile,
        suite_id,
        t0_sha,
        candidate_timestamp=cand_manifest.get("timestamp"),
        candidate_manifest=cand_manifest,
        candidate_gmeta=cand_gmeta,
        gates_yaml=gates_yaml,
        max_age_hours=max_age,
    )


PROTECTED_GIT_NOSYMLINK_PATHS = (
    "benchmarks",
    "data",
    "result",
    "pbench",
    "scripts",
    "pins",
)


def _verify_regular_git_blob_if_tracked(root: pathlib.Path, rel_entry: str) -> None:
    ls_proc = _run_subprocess_checked(
        ["git", "-C", str(root), "ls-files", "--stage", "-z", "--", rel_entry],
        capture_output=True,
        check=False,
    )
    if ls_proc.returncode == 0 and ls_proc.stdout:
        for rec in ls_proc.stdout.split(b"\0"):
            if not rec:
                continue
            mode_tok = rec.split(b" ", 1)[0].decode("ascii", errors="replace")
            if mode_tok == "120000":
                raise ValueError(
                    f"{rel_entry}: git symlink (mode 120000) is forbidden for benchmark evidence"
                )


def reject_git_symlinks_in_protected_trees(root: pathlib.Path) -> None:
    if not (root / ".git").exists():
        return
    idx_proc = _run_subprocess_checked(
        ["git", "-C", str(root), "ls-files", "--stage", "-z", "--", *PROTECTED_GIT_NOSYMLINK_PATHS],
        capture_output=True,
        check=False,
    )
    if idx_proc.returncode == 0 and idx_proc.stdout:
        for rec in idx_proc.stdout.split(b"\0"):
            if not rec:
                continue
            meta, _, rel_bytes = rec.partition(b"\t")
            mode_tok = meta.split(b" ", 1)[0].decode("ascii", errors="replace")
            if mode_tok == "120000":
                rel_s = rel_bytes.decode("utf-8", errors="replace")
                raise ValueError(
                    f"{rel_s}: git index symlink (mode 120000) is forbidden in protected benchmark tree"
                )
    head_probe = _run_subprocess_checked(
        ["git", "-C", str(root), "rev-parse", "--verify", "--quiet", "HEAD^{commit}"],
        capture_output=True,
        check=False,
    )
    if head_probe.returncode == 0:
        tree_proc = _run_subprocess_checked(
            [
                "git",
                "-C",
                str(root),
                "ls-tree",
                "-r",
                "-z",
                "HEAD",
                "--",
                *PROTECTED_GIT_NOSYMLINK_PATHS,
            ],
            capture_output=True,
            check=False,
        )
        if tree_proc.returncode == 0 and tree_proc.stdout:
            for rec in tree_proc.stdout.split(b"\0"):
                if not rec:
                    continue
                meta, _, rel_bytes = rec.partition(b"\t")
                mode_tok = meta.split(b" ", 1)[0].decode("ascii", errors="replace")
                if mode_tok == "120000":
                    rel_s = rel_bytes.decode("utf-8", errors="replace")
                    raise ValueError(
                        f"{rel_s}: git HEAD symlink (mode 120000) is forbidden in protected benchmark tree"
                    )


def compute_prior_main_check_shas(
    root: pathlib.Path,
    *,
    trusted_main_ref: str | None = None,
    push_base_sha: str | None = None,
) -> tuple[list[str], list[str]]:
    if not (root / ".git").exists():
        return [], []
    main_tip = resolve_trusted_main_ref(root, trusted_main_ref)
    hproc = _run_subprocess_checked(
        ["git", "-C", str(root), "rev-parse", "--verify", "--quiet", "HEAD^{commit}"],
        capture_output=True,
        text=True,
        check=False,
    )
    head_sha = hproc.stdout.strip() if hproc.returncode == 0 else ""
    main_fp = set(first_parent_commits(root, main_tip))
    immut_tree_shas: list[str] = []
    disq_forbid_shas: list[str] = []
    if main_tip != head_sha:
        disq_forbid_shas.append(main_tip)
        if head_sha:
            mb_proc = _run_subprocess_checked(
                ["git", "-C", str(root), "merge-base", main_tip, head_sha],
                capture_output=True,
                text=True,
                check=False,
            )
            mb_sha = mb_proc.stdout.strip()
            if mb_proc.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", mb_sha):
                immut_tree_shas.append(mb_sha)
                if mb_sha not in disq_forbid_shas:
                    disq_forbid_shas.append(mb_sha)
            else:
                immut_tree_shas.append(main_tip)
        else:
            immut_tree_shas.append(main_tip)
    if push_base_sha is not None and (main_tip == head_sha or push_base_sha in main_fp):
        if push_base_sha not in immut_tree_shas:
            immut_tree_shas.append(push_base_sha)
        if push_base_sha not in disq_forbid_shas:
            disq_forbid_shas.append(push_base_sha)
    return immut_tree_shas, disq_forbid_shas


def verify_prior_main_runs_immutable(
    root: pathlib.Path,
    prior_main_shas: list[str],
) -> None:
    for pm_sha in prior_main_shas:
        lt_proc = _run_subprocess_checked(
            ["git", "-C", str(root), "ls-tree", "-r", "--name-only", "-z", pm_sha, "--", "data/results"],
            capture_output=True,
            check=False,
        )
        if lt_proc.returncode != 0:
            raise ValueError(
                f"git ls-tree failed while verifying immutable main evidence at {pm_sha[:12]}"
            )
        committed_run_rels: set[str] = set()
        for raw_p in lt_proc.stdout.split(b"\0"):
            if not raw_p:
                continue
            rel_s = raw_p.decode("utf-8", errors="surrogateescape")
            rparts = pathlib.Path(rel_s).parts
            if (
                len(rparts) == 6
                and rparts[0] == "data"
                and rparts[1] == "results"
                and rparts[5] == "run.yaml"
            ):
                committed_run_rels.add("/".join(rparts[:5]))
        for rel_run_dir in sorted(committed_run_rels):
            local_manifest = root / rel_run_dir / "run.yaml"
            if not local_manifest.is_file():
                raise ValueError(
                    f"{rel_run_dir}: committed main benchmark evidence from {pm_sha[:12]} may not be deleted"
                )
            dproc = _run_subprocess_checked(
                ["git", "-C", str(root), "diff", "--quiet", "--no-renames", pm_sha, "--", rel_run_dir],
                capture_output=True,
                check=False,
            )
            uproc = _run_subprocess_checked(
                [
                    "git",
                    "-C",
                    str(root),
                    "ls-files",
                    "--others",
                    "--exclude-standard",
                    "-z",
                    "--",
                    rel_run_dir,
                ],
                capture_output=True,
                check=False,
            )
            if dproc.returncode != 0 or uproc.returncode != 0 or bool(uproc.stdout):
                raise ValueError(
                    f"{rel_run_dir}: committed main benchmark evidence from {pm_sha[:12]} is immutable "
                    "and may not be modified"
                )


def _assert_run_not_in_prior_main(
    root: pathlib.Path,
    rel_entry: str,
    prof: str,
    sid: str,
    crun: str,
    prior_main_shas: list[str],
) -> None:
    rel_manifest = f"data/results/{prof}/{sid}/{crun}/run.yaml"
    for pm_sha in prior_main_shas:
        mprobe = _run_subprocess_checked(
            ["git", "-C", str(root), "ls-tree", "-z", pm_sha, "--", rel_manifest],
            capture_output=True,
            check=False,
        )
        if mprobe.returncode != 0:
            raise ValueError(
                f"{rel_entry}: git ls-tree failed while checking {pm_sha[:12]}:{rel_manifest}"
            )
        if bool(mprobe.stdout):
            raise ValueError(
                f"{rel_entry}: refusing to disqualify already-committed main candidate_run {crun!r} "
                f"(present in {pm_sha[:12]})"
            )


def _verify_append_only_ledger_against_base(
    root: pathlib.Path,
    data_root: pathlib.Path,
    rel_entry: str,
    base_commit_sha: str,
    base_label: str,
    *,
    prior_main_shas: list[str] | None = None,
) -> set[pathlib.Path]:
    parts = pathlib.Path(rel_entry).relative_to("data/results").parts
    ledger_file = pathlib.Path(os.path.abspath(str(root / rel_entry)))
    reject_symlinks_along_path(ledger_file, stop_at=root)
    _verify_regular_git_blob_if_tracked(root, rel_entry)
    if os.path.islink(ledger_file) or not ledger_file.is_file():
        raise ValueError(
            f"{rel_entry}: pre-measurement pairing ledger may not be deleted, renamed, or symlinked"
        )
    cat_proc = _run_subprocess_checked(
        ["git", "-C", str(root), "cat-file", "-e", f"{base_commit_sha}:{rel_entry}"],
        capture_output=True,
        check=False,
    )
    if cat_proc.returncode == 0:
        show_base = _run_subprocess_checked(
            ["git", "-C", str(root), "show", f"{base_commit_sha}:{rel_entry}"],
            capture_output=True,
            check=False,
        )
        if show_base.returncode != 0:
            raise ValueError(f"cannot read base {base_commit_sha[:12]}:{rel_entry}")
        base_bytes = show_base.stdout
    else:
        base_bytes = b""
    try:
        head_bytes = _read_regular_bytes_nofollow(ledger_file)
    except OSError as exc:
        raise ValueError(f"{rel_entry}: unreadable or non-regular pairing ledger: {exc}") from exc
    if head_bytes and not head_bytes.endswith(b"\n"):
        raise ValueError(
            f"{rel_entry}: pre-measurement pairing ledger must end with a trailing newline (LF)"
        )
    if (base_bytes and not base_bytes.endswith(b"\n")) or not head_bytes.startswith(base_bytes):
        raise ValueError(
            f"{rel_entry}: pre-measurement pairing ledger is strictly append-only; "
            f"historical entries from {base_label} may not be edited or deleted"
        )

    base_open_started: set[str] = set()
    base_active_completed: dict[str, str] = {}
    base_terminal: set[str] = set()
    base_seen_runs: set[str] = set()
    for bline in base_bytes.decode("utf-8").splitlines():
        if not bline.strip():
            continue
        bobj = json.loads(bline)
        if not isinstance(bobj, dict):
            continue
        biid = bobj.get("intent_id")
        bphase = bobj.get("phase")
        bcrun = bobj.get("candidate_run")
        if isinstance(bcrun, str) and bcrun:
            base_seen_runs.add(bcrun)
        if not isinstance(biid, str) or not biid:
            continue
        if bphase == "started":
            base_open_started.add(biid)
        elif bphase == "aborted":
            base_open_started.discard(biid)
            base_terminal.add(biid)
        elif bphase == "completed":
            base_open_started.discard(biid)
            if isinstance(bcrun, str) and bcrun:
                base_active_completed[biid] = bcrun
        elif bphase == "disqualified":
            base_active_completed.pop(biid, None)
            base_terminal.add(biid)

    appended_bytes = head_bytes[len(base_bytes) :]
    appended_runs: set[pathlib.Path] = set()
    if appended_bytes:
        eff_prior_main = list(prior_main_shas or [])
        app_open_started: set[str] = set()
        app_active_completed: dict[str, str] = {}
        raw_appended_lines = appended_bytes.decode("utf-8").split("\n")[:-1]
        for aline in raw_appended_lines:
            if not aline.strip():
                raise ValueError(f"{rel_entry}: appended JSONL contains blank line")
            try:
                aobj = json.loads(aline)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{rel_entry}: malformed appended JSONL line: {exc}") from exc
            if not isinstance(aobj, dict):
                raise ValueError(f"{rel_entry}: appended JSONL entry must be an object")
            iid = aobj.get("intent_id")
            if not isinstance(iid, str) or not iid:
                raise ValueError(f"{rel_entry}: appended entry missing intent_id")
            phase = aobj.get("phase")
            crun = aobj.get("candidate_run")
            if iid in base_terminal:
                raise ValueError(
                    f"{rel_entry}: appended entry reuses closed historical intent_id {iid!r} from {base_label}"
                )
            if phase == "started":
                if iid in base_open_started or iid in base_active_completed or iid in app_open_started or iid in app_active_completed:
                    raise ValueError(
                        f"{rel_entry}: appended started entry reuses historical intent_id {iid!r} from {base_label}"
                    )
                app_open_started.add(iid)
            elif phase == "aborted":
                if iid in base_open_started:
                    base_open_started.remove(iid)
                    base_terminal.add(iid)
                elif iid in app_open_started:
                    app_open_started.remove(iid)
                    base_terminal.add(iid)
                else:
                    raise ValueError(
                        f"{rel_entry}: appended aborted entry reuses non-open historical intent_id {iid!r} from {base_label}"
                    )
            elif phase == "completed":
                if not isinstance(crun, str) or not crun:
                    raise ValueError(f"{rel_entry}: appended completed entry missing candidate_run")
                if crun in base_seen_runs:
                    raise ValueError(
                        f"{rel_entry}: appended entry targets already-committed historical candidate_run {crun!r}"
                    )
                if iid in base_open_started:
                    base_open_started.remove(iid)
                elif iid in app_open_started:
                    app_open_started.remove(iid)
                else:
                    raise ValueError(
                        f"{rel_entry}: appended completed entry reuses non-open historical intent_id {iid!r} from {base_label}"
                    )
                base_seen_runs.add(crun)
                app_active_completed[iid] = crun
                appended_runs.add((data_root / parts[0] / parts[1] / crun).resolve())
            elif phase == "disqualified":
                if not isinstance(crun, str) or not crun:
                    raise ValueError(f"{rel_entry}: appended disqualified entry missing candidate_run")
                _assert_run_not_in_prior_main(
                    root, rel_entry, parts[0], parts[1], crun, eff_prior_main
                )
                if iid in app_active_completed and app_active_completed[iid] == crun:
                    app_active_completed.pop(iid)
                    base_terminal.add(iid)
                    appended_runs.discard((data_root / parts[0] / parts[1] / crun).resolve())
                elif iid in base_active_completed and base_active_completed[iid] == crun:
                    base_active_completed.pop(iid)
                    base_terminal.add(iid)
                    appended_runs.discard((data_root / parts[0] / parts[1] / crun).resolve())
                else:
                    raise ValueError(
                        f"{rel_entry}: appended disqualified entry for {iid!r} ({crun!r}) has no matching active completed entry"
                    )
            else:
                raise ValueError(
                    f"{rel_entry}: invalid appended phase {phase!r} (expected started/completed/aborted/disqualified)"
                )
    return appended_runs


def validate_pairing_ledger_state_machine(
    ledger_path: pathlib.Path,
    raw_bytes: bytes,
    *,
    t0_sha: str | None = None,
    has_git: bool = False,
    check_disqualified_dirs_absent: bool = True,
    verify_active_completed_runs_on_disk: bool = False,
) -> dict[str, tuple[int, dict, datetime.datetime]]:
    if not raw_bytes:
        return {}
    if not raw_bytes.endswith(b"\n"):
        raise ValueError(
            f"{ledger_path}: pre-measurement pairing ledger must end with a trailing newline (LF)"
        )
    raw_lines = raw_bytes.decode("utf-8").split("\n")[:-1]
    open_started: dict[str, tuple[int, dict, datetime.datetime]] = {}
    active_completed: dict[str, tuple[int, dict, datetime.datetime]] = {}
    terminal_intents: set[str] = set()
    seen_candidate_runs: set[str] = set()
    for idx, raw_line in enumerate(raw_lines, start=1):
        loc = f"{ledger_path}:{idx}"
        if not raw_line.strip():
            raise ValueError(f"{loc}: blank line not allowed in pre-measurement pairing ledger")
        try:
            obj = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{loc}: invalid JSON object: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{loc}: expected JSON object")
        iid = obj.get("intent_id")
        if not isinstance(iid, str) or not iid.strip():
            raise ValueError(f"{loc}: missing non-empty intent_id")
        phase = obj.get("phase")
        if phase == "started":
            if iid in open_started or iid in active_completed or iid in terminal_intents:
                raise ValueError(f"{loc}: duplicate started intent_id {iid!r}")
            start_dt = parse_aware_iso_timestamp(loc, obj.get("recorded_at"))
            cand_cm = obj.get("candidate_commit")
            if (
                not isinstance(cand_cm, str)
                or not re.fullmatch(r"[0-9a-f]{40}", cand_cm)
                or (t0_sha is not None and cand_cm == t0_sha)
            ):
                raise ValueError(
                    f"{loc}: started entry candidate_commit={cand_cm!r} must be a non-T0 40-hex SHA"
                )
            if not is_valid_t0_run_dir_name(obj.get("t0_run")):
                raise ValueError(f"{loc}: started entry missing valid t0_run")
            if not isinstance(obj.get("t0_evidence_sha256"), str) or not re.fullmatch(
                r"[0-9a-f]{64}", obj["t0_evidence_sha256"]
            ):
                raise ValueError(f"{loc}: started entry missing 64-hex t0_evidence_sha256")
            if has_git or "t0_registration_commit" in obj:
                if not isinstance(obj.get("t0_registration_commit"), str) or not re.fullmatch(
                    r"[0-9a-f]{40}", obj["t0_registration_commit"]
                ):
                    raise ValueError(f"{loc}: started entry missing 40-hex t0_registration_commit")
            open_started[iid] = (idx, obj, start_dt)
        elif phase == "aborted":
            if iid not in open_started or iid in active_completed or iid in terminal_intents:
                raise ValueError(
                    f"{loc}: aborted entry for unopened or already-completed/closed intent_id {iid!r}"
                )
            _, _, start_dt = open_started.pop(iid)
            abort_dt = parse_aware_iso_timestamp(loc, obj.get("aborted_at"))
            if abort_dt < start_dt:
                raise ValueError(
                    f"{loc}: aborted_at ({obj.get('aborted_at')}) precedes started recorded_at"
                )
            if obj.get("candidate_run") is not None:
                raise ValueError(f"{loc}: aborted entry must not declare candidate_run")
            terminal_intents.add(iid)
        elif phase == "completed":
            if iid not in open_started or iid in active_completed or iid in terminal_intents:
                raise ValueError(
                    f"{loc}: completed entry for unopened or already-closed intent_id {iid!r}"
                )
            _, s_row, start_dt = open_started.pop(iid)
            comp_dt = parse_aware_iso_timestamp(loc, obj.get("completed_at"))
            if comp_dt < start_dt:
                raise ValueError(
                    f"{loc}: completed_at ({obj.get('completed_at')}) precedes started recorded_at"
                )
            crun = obj.get("candidate_run")
            if (
                not isinstance(crun, str)
                or not crun
                or crun in (".", "..")
                or "/" in crun
                or "\\" in crun
                or pathlib.Path(crun).name != crun
            ):
                raise ValueError(f"{loc}: completed entry has invalid candidate_run {crun!r}")
            if crun in seen_candidate_runs:
                raise ValueError(f"{loc}: duplicate completed entry for candidate_run {crun!r}")
            if (
                obj.get("candidate_commit") != s_row.get("candidate_commit")
                or obj.get("t0_run") != s_row.get("t0_run")
                or obj.get("t0_evidence_sha256") != s_row.get("t0_evidence_sha256")
                or obj.get("t0_registration_commit") != s_row.get("t0_registration_commit")
            ):
                raise ValueError(
                    f"{loc}: completed entry fields do not match started entry for intent_id {iid!r}"
                )
            if not isinstance(obj.get("binary_sha256"), str) or not re.fullmatch(
                r"[0-9a-f]{64}", obj["binary_sha256"]
            ):
                raise ValueError(f"{loc}: completed entry missing 64-hex binary_sha256")
            seen_candidate_runs.add(crun)
            active_completed[iid] = (idx, obj, comp_dt)
        elif phase == "disqualified":
            if iid not in active_completed or iid in terminal_intents:
                raise ValueError(
                    f"{loc}: disqualified entry requires a preceding active completed entry for intent_id {iid!r}"
                )
            _, comp_row, comp_dt = active_completed.pop(iid)
            disq_dt = parse_aware_iso_timestamp(loc, obj.get("disqualified_at"))
            if disq_dt < comp_dt:
                raise ValueError(
                    f"{loc}: disqualified_at ({obj.get('disqualified_at')}) precedes completed_at"
                )
            crun = obj.get("candidate_run")
            if crun != comp_row.get("candidate_run"):
                raise ValueError(
                    f"{loc}: disqualified candidate_run={crun!r} != completed {comp_row.get('candidate_run')!r}"
                )
            reason = obj.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"{loc}: disqualified entry missing non-empty reason")
            if check_disqualified_dirs_absent:
                disq_dir = ledger_path.parent / str(crun)
                if os.path.lexists(disq_dir):
                    raise ValueError(
                        f"{loc}: disqualified candidate_run {crun!r} still exists at {disq_dir}; "
                        "remove disqualified run directories before committing"
                    )
            terminal_intents.add(iid)
        else:
            raise ValueError(
                f"{loc}: invalid phase {phase!r} (expected started/completed/aborted/disqualified)"
            )
    if verify_active_completed_runs_on_disk:
        for _, s_row, _ in open_started.values():
            t0_ref_name = str(s_row["t0_run"])
            t0_ref_dir = ledger_path.parent / t0_ref_name
            reject_symlinks_along_path(t0_ref_dir)
            if not t0_ref_dir.is_dir() or t0_ref_dir.is_symlink():
                raise ValueError(
                    f"{ledger_path}: open started entry references missing T0 baseline {t0_ref_dir}"
                )
            reject_symlinks_in_subtree(t0_ref_dir)
            if compute_t0_evidence_sha256(t0_ref_dir) != s_row.get("t0_evidence_sha256"):
                raise ValueError(
                    f"{ledger_path}: open started entry t0_evidence_sha256 does not match {t0_ref_dir}"
                )
        for comp_line, comp_row, comp_dt in sorted(
            active_completed.values(), key=lambda x: x[0]
        ):
            loc = f"{ledger_path}:{comp_line}"
            crun = str(comp_row["candidate_run"])
            raw_crun_dir = ledger_path.parent / crun
            reject_symlinks_along_path(raw_crun_dir)
            if not raw_crun_dir.is_dir() or raw_crun_dir.is_symlink():
                raise ValueError(
                    f"{loc}: completed entry references missing or non-directory candidate_run {crun!r} ({raw_crun_dir})"
                )
            reject_symlinks_in_subtree(raw_crun_dir)
            crun_dir = raw_crun_dir.resolve()
            try:
                _read_regular_bytes_nofollow(crun_dir / "gates.json")
                cmanifest = yaml.safe_load(
                    _read_regular_utf8_nofollow(crun_dir / "run.yaml")
                )
                pin_raw = _read_regular_utf8_nofollow(crun_dir / "t0_baseline.txt")
            except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
                raise ValueError(
                    f"{loc}: missing or non-regular run artifacts in {crun_dir}: {exc}"
                ) from exc
            if not isinstance(cmanifest, dict):
                raise ValueError(f"{loc}: malformed run.yaml in {crun_dir}")
            got_cm = (cmanifest.get("library") or {}).get("commit")
            got_bin_sha = (cmanifest.get("binary") or {}).get("sha256")
            got_ts = parse_aware_iso_timestamp(
                f"{crun_dir}/run.yaml", cmanifest.get("timestamp")
            )
            pin_name, pin_ev_sha, pin_reg_cm = parse_t0_baseline_pin(
                crun_dir / "t0_baseline.txt", raw_text_override=pin_raw
            )
            if (
                got_cm != comp_row.get("candidate_commit")
                or (t0_sha is not None and got_cm == t0_sha)
                or got_bin_sha != comp_row.get("binary_sha256")
                or got_ts != comp_dt
                or pin_name != comp_row.get("t0_run")
                or pin_ev_sha != comp_row.get("t0_evidence_sha256")
                or pin_reg_cm != comp_row.get("t0_registration_commit")
            ):
                raise ValueError(
                    f"{loc}: completed entry for {crun!r} does not match {crun_dir}/run.yaml or t0_baseline.txt"
                )
    return active_completed


def validate_suite_pairing_ledger(
    ledger_path: pathlib.Path,
    data_root: pathlib.Path,
    validated_run_dirs: set[pathlib.Path],
    validated_t0_dirs: set[pathlib.Path],
    *,
    t0_sha: str,
    has_git: bool,
) -> None:
    reject_symlinks_along_path(ledger_path, stop_at=data_root.parent.parent)
    rel_parts = ledger_path.relative_to(data_root).parts
    if len(rel_parts) != 3 or rel_parts[2] != PREMEASUREMENT_LEDGER_FILENAME:
        raise ValueError(
            f"unexpected pairing ledger path {ledger_path}; expected data/results/<profile>/<suite>/{PREMEASUREMENT_LEDGER_FILENAME}"
        )
    if has_git:
        _verify_regular_git_blob_if_tracked(
            data_root.parent.parent, f"data/results/{'/'.join(rel_parts)}"
        )
    try:
        raw_bytes = _read_regular_bytes_nofollow(ledger_path)
    except OSError as exc:
        raise ValueError(f"{ledger_path}: unreadable or non-regular pairing ledger: {exc}") from exc
    if not raw_bytes:
        return
    active_completed = validate_pairing_ledger_state_machine(
        ledger_path,
        raw_bytes,
        t0_sha=t0_sha,
        has_git=has_git,
        check_disqualified_dirs_absent=True,
    )

    for comp_line, comp_row, comp_dt in sorted(active_completed.values(), key=lambda x: x[0]):
        loc = f"{ledger_path}:{comp_line}"
        crun = str(comp_row["candidate_run"])
        crun_dir = (ledger_path.parent / crun).resolve()
        if crun_dir not in validated_run_dirs or crun_dir in validated_t0_dirs:
            raise ValueError(
                f"{loc}: completed entry references candidate_run {crun!r} ({crun_dir}), "
                "which is missing, a T0 baseline, or not a gate-validated candidate run directory"
            )
        try:
            cmanifest = yaml.safe_load(_read_regular_utf8_nofollow(crun_dir / "run.yaml"))
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(f"{loc}: unreadable or non-regular run.yaml in {crun_dir}: {exc}") from exc
        if not isinstance(cmanifest, dict):
            raise ValueError(f"{loc}: malformed run.yaml in {crun_dir}")
        got_cm = (cmanifest.get("library") or {}).get("commit")
        got_bin_sha = (cmanifest.get("binary") or {}).get("sha256")
        got_ts = parse_aware_iso_timestamp(f"{crun_dir}/run.yaml", cmanifest.get("timestamp"))
        pin_file = crun_dir / "t0_baseline.txt"
        if not pin_file.is_file():
            raise ValueError(f"{loc}: missing {pin_file} for completed candidate run")
        pin_name, pin_ev_sha, pin_reg_cm = parse_t0_baseline_pin(pin_file)
        if (
            got_cm != comp_row.get("candidate_commit")
            or got_cm == t0_sha
            or got_bin_sha != comp_row.get("binary_sha256")
            or got_ts != comp_dt
            or pin_name != comp_row.get("t0_run")
            or pin_ev_sha != comp_row.get("t0_evidence_sha256")
            or pin_reg_cm != comp_row.get("t0_registration_commit")
        ):
            raise ValueError(
                f"{loc}: completed entry for {crun!r} does not match {crun_dir}/run.yaml or t0_baseline.txt"
            )


def validate_repository_evidence(
    repo_root: pathlib.Path,
    gates_yaml: pathlib.Path | None = None,
    *,
    trusted_policy_ref: str | None = None,
    trusted_main_ref: str | None = None,
    trusted_active_t0_ref: str | None = None,
    previous_tree_ref: str | None = None,
    run_toolkit_checks: bool = True,
) -> None:
    from campaign_toolkit.campaign import page_source
    from campaign_toolkit.check_generated import record_pages

    root = repo_root.resolve()
    has_git = (root / ".git").exists()
    raw_gyaml = gates_yaml or (root / "benchmarks" / "t0-gates.yaml")
    reject_symlinks_along_path(raw_gyaml)
    gyaml = raw_gyaml.resolve()
    data_root = root / "data" / "results"
    result_root = root / "result"
    reject_symlinks_in_subtree(root / "benchmarks", stop_at=root)
    reject_symlinks_in_subtree(root / "data", stop_at=root)
    reject_symlinks_in_subtree(result_root, stop_at=root)
    reject_git_symlinks_in_protected_trees(root)
    manifests = sorted(data_root.rglob("run.yaml")) if data_root.is_dir() else []
    pages = record_pages(result_root) if result_root.is_dir() else []

    local_gcfg, local_gsrc = load_gates_config_dict(gyaml, root, trusted_gates_ref=None)
    local_t0_sha, _, local_thresh = validate_gates_config(local_gcfg, local_gsrc)
    validate_inplace_policy_family_names(local_gcfg, local_gsrc, root, trusted_gates_ref=None)
    local_active = parse_active_t0_baselines(local_gcfg, local_gsrc)
    local_inplace_policy = parse_distributed_inplace_indep_policy(
        local_thresh, local_gsrc, baseline_commit=local_t0_sha
    )

    changed_run_dirs: set[pathlib.Path] = set()
    changed_evidence_files: list[str] = []
    changed_has_non_t0 = False
    policy_ref_sha: str | None = None
    push_base_sha: str | None = None
    immut_main_shas: list[str] = []
    disq_forbid_shas: list[str] = []
    eff_main_ref = (
        trusted_main_ref
        if trusted_main_ref is not None
        else ("refs/remotes/origin/main" if trusted_policy_ref is not None else None)
    )
    eff_active_t0_ref = trusted_active_t0_ref
    if (
        eff_active_t0_ref is None
        and has_git
        and trusted_policy_ref is not None
        and re.fullmatch(r"[0-9a-f]{40}", trusted_policy_ref.strip())
    ):
        canonical_main_sha = resolve_trusted_main_ref(root, eff_main_ref)
        cand_psha = trusted_policy_ref.strip()
        if cand_psha in set(first_parent_commits(root, canonical_main_sha)):
            eff_active_t0_ref = cand_psha
    elif has_git and eff_active_t0_ref is not None:
        eff_active_t0_ref = resolve_pinned_main_policy_ref(
            root, eff_active_t0_ref, trusted_main_ref=eff_main_ref
        )
    gcfg, gsrc, t0_sha = local_gcfg, local_gsrc, local_t0_sha
    if trusted_policy_ref is not None:
        policy_ref_sha = resolve_git_branch_or_commit_ref(root, trusted_policy_ref)
        immut_main_shas, disq_forbid_shas = compute_prior_main_check_shas(
            root, trusted_main_ref=eff_main_ref, push_base_sha=None
        )
        verify_prior_main_runs_immutable(root, immut_main_shas)
        mb_proc = subprocess.run(
            ["git", "-C", str(root), "merge-base", policy_ref_sha, "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if mb_proc.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}", mb_proc.stdout.strip()):
            raise ValueError(
                f"git merge-base {trusted_policy_ref} ({policy_ref_sha[:12]}) HEAD failed: "
                f"{mb_proc.stderr.strip()}"
            )
        mbase_sha = mb_proc.stdout.strip()
        diff_proc = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "diff",
                "--name-only",
                "--no-renames",
                "-z",
                mbase_sha,
                "--",
                "data/results",
                "result",
            ],
            capture_output=True,
            check=False,
        )
        if diff_proc.returncode != 0:
            raise ValueError(
                f"git diff --name-only --no-renames -z {mbase_sha[:12]} failed: "
                f"{diff_proc.stderr.decode('utf-8', errors='replace').strip()}"
            )
        untracked_ev_proc = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "ls-files",
                "--others",
                "--exclude-standard",
                "-z",
                "--",
                "data/results",
                "result",
            ],
            capture_output=True,
            check=False,
        )
        if untracked_ev_proc.returncode != 0:
            raise ValueError("git ls-files --others failed under data/results result")
        seen_rel_entries: set[str] = set()
        for raw_entry in diff_proc.stdout.split(b"\0") + untracked_ev_proc.stdout.split(b"\0"):
            if not raw_entry:
                continue
            rel_entry = raw_entry.decode("utf-8", errors="surrogateescape")
            if rel_entry in seen_rel_entries:
                continue
            seen_rel_entries.add(rel_entry)
            _verify_regular_git_blob_if_tracked(root, rel_entry)
            changed_evidence_files.append(rel_entry)
            rel_path = pathlib.Path(rel_entry)
            if (
                len(rel_path.parts) >= 2
                and rel_path.parts[0] == "data"
                and rel_path.parts[1] == "results"
            ):
                parts = rel_path.relative_to("data/results").parts
                if len(parts) >= 4:
                    changed_run_dirs.add((data_root / parts[0] / parts[1] / parts[2]).resolve())
                elif len(parts) == 3 and parts[2] == PREMEASUREMENT_LEDGER_FILENAME:
                    changed_has_non_t0 = True
                    changed_run_dirs.update(
                        _verify_append_only_ledger_against_base(
                            root,
                            data_root,
                            rel_entry,
                            mbase_sha,
                            trusted_policy_ref,
                            prior_main_shas=disq_forbid_shas,
                        )
                    )
                else:
                    changed_has_non_t0 = True
            elif (
                len(rel_path.parts) >= 2
                and rel_path.parts[0] == "result"
                and rel_entry not in ("result/INDEX.md", "result/HISTORY.md")
            ):
                pfile = root / rel_entry
                if pfile.is_file():
                    psrc = page_source(pfile)
                    if psrc is not None:
                        changed_run_dirs.add(psrc.resolve())
                    else:
                        changed_has_non_t0 = True
                else:
                    changed_has_non_t0 = True

        # Only require base-branch t0-gates.yaml to satisfy the current schema when the PR
        # modifies data/results/ or result/ (allowing pure schema/policy migration PRs to land first).
        if changed_evidence_files:
            gcfg, gsrc = load_gates_config_dict(gyaml, root, trusted_gates_ref=policy_ref_sha)
            t0_sha, _, _ = validate_gates_config(gcfg, gsrc)
            validate_inplace_policy_family_names(
                gcfg, gsrc, root, trusted_gates_ref=policy_ref_sha
            )
            for policy_key in (
                "schema_version",
                "baseline_tag",
                "baseline_commit",
                "approved_suite_sha256",
                "noise_disqualification",
                "thresholds",
            ):
                if local_gcfg.get(policy_key) != gcfg.get(policy_key):
                    raise ValueError(
                        f"pull request modifying data/results/ or result/ may not modify "
                        f"t0-gates.yaml {policy_key!r} (land gate policy changes on {trusted_policy_ref} first)"
                    )

        for cdir in changed_run_dirs:
            cmpath = cdir / "run.yaml"
            try:
                raw_cm_tmp = _read_regular_utf8_nofollow(cmpath)
            except FileNotFoundError:
                changed_has_non_t0 = True
            except (OSError, UnicodeDecodeError) as exc:
                raise ValueError(f"unreadable or non-regular {cmpath}: {exc}") from exc
            else:
                m_tmp = yaml.safe_load(raw_cm_tmp)
                if not isinstance(m_tmp, dict) or (m_tmp.get("library") or {}).get("commit") != t0_sha:
                    changed_has_non_t0 = True

        if (
            changed_evidence_files
            and changed_has_non_t0
            and local_gcfg.get("active_t0_baselines") != gcfg.get("active_t0_baselines")
        ):
            raise ValueError(
                "candidate pull request may not modify active_t0_baselines in benchmarks/t0-gates.yaml "
                f"(land the T0 baseline PR on {trusted_main_ref or trusted_policy_ref} before measuring candidates)"
            )
    elif has_git:
        push_label = ""
        if previous_tree_ref is not None:
            push_base_sha = resolve_git_branch_or_commit_ref(root, previous_tree_ref)
            push_label = previous_tree_ref
        else:
            p1 = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "--verify", "--quiet", "HEAD~1^{commit}"],
                capture_output=True,
                text=True,
                check=False,
            )
            if p1.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", p1.stdout.strip()):
                push_base_sha = p1.stdout.strip()
                push_label = "HEAD~1"
        immut_main_shas, disq_forbid_shas = compute_prior_main_check_shas(
            root, trusted_main_ref=eff_main_ref, push_base_sha=push_base_sha
        )
        verify_prior_main_runs_immutable(root, immut_main_shas)
        if push_base_sha is not None:
            pdiff = subprocess.run(
                [
                    "git",
                    "-C",
                    str(root),
                    "diff",
                    "--name-only",
                    "--no-renames",
                    "-z",
                    push_base_sha,
                    "--",
                    "data/results",
                    "result",
                ],
                capture_output=True,
                check=False,
            )
            if pdiff.returncode != 0:
                raise ValueError(
                    f"git diff --name-only --no-renames -z {push_base_sha[:12]} failed"
                )
            puntracked = subprocess.run(
                [
                    "git",
                    "-C",
                    str(root),
                    "ls-files",
                    "--others",
                    "--exclude-standard",
                    "-z",
                    "--",
                    "data/results",
                    "result",
                ],
                capture_output=True,
                check=False,
            )
            if puntracked.returncode != 0:
                raise ValueError("git ls-files --others failed under data/results result")
            seen_push_entries: set[str] = set()
            for raw_entry in pdiff.stdout.split(b"\0") + puntracked.stdout.split(b"\0"):
                if not raw_entry:
                    continue
                rel_entry = raw_entry.decode("utf-8", errors="surrogateescape")
                if rel_entry in seen_push_entries:
                    continue
                seen_push_entries.add(rel_entry)
                _verify_regular_git_blob_if_tracked(root, rel_entry)
                changed_evidence_files.append(rel_entry)
                rel_path = pathlib.Path(rel_entry)
                if (
                    len(rel_path.parts) >= 2
                    and rel_path.parts[0] == "data"
                    and rel_path.parts[1] == "results"
                ):
                    parts = rel_path.relative_to("data/results").parts
                    if len(parts) >= 4:
                        changed_run_dirs.add((data_root / parts[0] / parts[1] / parts[2]).resolve())
                    elif len(parts) == 3 and parts[2] == PREMEASUREMENT_LEDGER_FILENAME:
                        changed_has_non_t0 = True
                        changed_run_dirs.update(
                            _verify_append_only_ledger_against_base(
                                root,
                                data_root,
                                rel_entry,
                                push_base_sha,
                                push_label,
                                prior_main_shas=disq_forbid_shas,
                            )
                        )
                    else:
                        changed_has_non_t0 = True
                elif (
                    len(rel_path.parts) >= 2
                    and rel_path.parts[0] == "result"
                    and rel_entry not in ("result/INDEX.md", "result/HISTORY.md")
                ):
                    pfile = root / rel_entry
                    if pfile.is_file():
                        psrc = page_source(pfile)
                        if psrc is not None:
                            changed_run_dirs.add(psrc.resolve())
                        else:
                            changed_has_non_t0 = True
                    else:
                        changed_has_non_t0 = True

            if changed_evidence_files and gyaml.resolve() == (root / "benchmarks" / "t0-gates.yaml").resolve():
                gcfg, gsrc = load_gates_config_dict(gyaml, root, trusted_gates_ref=push_base_sha)
                t0_sha, _, _ = validate_gates_config(gcfg, gsrc)
                validate_inplace_policy_family_names(
                    gcfg, gsrc, root, trusted_gates_ref=push_base_sha
                )
                for policy_key in (
                    "schema_version",
                    "baseline_tag",
                    "baseline_commit",
                    "approved_suite_sha256",
                    "noise_disqualification",
                    "thresholds",
                ):
                    if local_gcfg.get(policy_key) != gcfg.get(policy_key):
                        raise ValueError(
                            f"push modifying data/results/ or result/ may not simultaneously modify "
                            f"t0-gates.yaml {policy_key!r} relative to {push_label} ({push_base_sha[:12]}); "
                            "land gate policy changes in a separate commit first"
                        )
                for cdir in changed_run_dirs:
                    cmpath = cdir / "run.yaml"
                    try:
                        raw_cm_tmp = _read_regular_utf8_nofollow(cmpath)
                    except FileNotFoundError:
                        changed_has_non_t0 = True
                    except (OSError, UnicodeDecodeError) as exc:
                        raise ValueError(f"unreadable or non-regular {cmpath}: {exc}") from exc
                    else:
                        m_tmp = yaml.safe_load(raw_cm_tmp)
                        if not isinstance(m_tmp, dict) or (m_tmp.get("library") or {}).get("commit") != t0_sha:
                            changed_has_non_t0 = True
                if (
                    changed_has_non_t0
                    and local_gcfg.get("active_t0_baselines") != gcfg.get("active_t0_baselines")
                ):
                    raise ValueError(
                        "candidate push may not simultaneously modify active_t0_baselines in "
                        "benchmarks/t0-gates.yaml (land the T0 baseline commit on main before measuring candidates)"
                    )

    validated_run_dirs: set[pathlib.Path] = set()
    validated_t0_dirs: set[pathlib.Path] = set()
    if manifests:
        for mpath in manifests:
            rel_parts = mpath.relative_to(data_root).parts
            if len(rel_parts) != 4:
                raise ValueError(
                    f"unexpected manifest layout {mpath}; expected data/results/<profile>/<suite>/<run>/run.yaml"
                )
        if run_toolkit_checks:
            vr = subprocess.run(
                [sys.executable, str(root / "scripts" / "validate_run.py"), *(str(m) for m in manifests)],
                cwd=str(root),
                check=False,
            )
            if vr.returncode != 0:
                raise ValueError("scripts/validate_run.py failed on recorded manifests")

        if policy_ref_sha is not None and bool(changed_evidence_files):
            eval_policy_ref: str | None = policy_ref_sha
        elif (
            push_base_sha is not None
            and bool(changed_evidence_files)
            and gyaml.resolve() == (root / "benchmarks" / "t0-gates.yaml").resolve()
        ):
            eval_policy_ref = push_base_sha
        else:
            eval_policy_ref = None
        for mpath in manifests:
            run_dir = mpath.parent.resolve()
            try:
                manifest = yaml.safe_load(_read_regular_utf8_nofollow(mpath))
            except (OSError, UnicodeDecodeError) as exc:
                raise ValueError(f"unreadable or non-regular manifest {mpath}: {exc}") from exc
            lib_meta = manifest.get("library") or {}
            lib_commit = lib_meta.get("commit")
            if policy_ref_sha is not None and bool(changed_evidence_files):
                req_current_t0 = run_dir in changed_run_dirs
            elif trusted_policy_ref is None and has_git:
                req_current_t0 = True if push_base_sha is None else (run_dir in changed_run_dirs)
            else:
                req_current_t0 = False
            if lib_commit == t0_sha:
                base_dir = run_dir
            else:
                base_dir = resolve_t0_baseline_run(
                    root,
                    run_dir,
                    gyaml,
                    require_pinned=True,
                    trusted_gates_ref=eval_policy_ref,
                    trusted_main_ref=eff_main_ref,
                    trusted_active_t0_ref=eff_active_t0_ref,
                    require_current_active_t0=req_current_t0,
                )
                if base_dir is None:
                    raise ValueError(
                        f"missing T0 ({t0_sha[:12]}) baseline for "
                        f"({manifest.get('target_profile')}, {manifest.get('suite_id')})"
                    )
            waivers = load_waiver_patterns(run_dir)
            code, lines = evaluate(
                gyaml,
                base_dir,
                run_dir,
                base_dir / "gates.json",
                run_dir / "gates.json",
                allow_newly_skipped=waivers,
                repo_root=root,
                trusted_gates_ref=eval_policy_ref,
                trusted_main_ref=eff_main_ref,
                trusted_active_t0_ref=eff_active_t0_ref,
                require_current_active_t0=req_current_t0,
            )
            if code != 0:
                joined = "\n  ".join(lines)
                raise ValueError(
                    f"check_t0_gates failed on {run_dir} (exit {code}):\n  {joined}"
                )
            validated_run_dirs.add(run_dir)
            if (
                lib_commit == local_t0_sha
                and lib_commit == t0_sha
                and lib_meta.get("dirty") is False
            ):
                validated_t0_dirs.add(run_dir)
            print(f"T0 gates PASS: {run_dir}")

    if data_root.is_dir():
        for ledger_path in sorted(data_root.rglob(PREMEASUREMENT_LEDGER_FILENAME)):
            validate_suite_pairing_ledger(
                ledger_path,
                data_root,
                validated_run_dirs,
                validated_t0_dirs,
                t0_sha=t0_sha,
                has_git=has_git,
            )

    exempt_check_refs: list[str] = []
    if has_git:
        exempt_check_refs.append(resolve_trusted_main_ref(root, eff_main_ref))
        if policy_ref_sha is not None and policy_ref_sha not in exempt_check_refs:
            exempt_check_refs.append(policy_ref_sha)
    if any(local_inplace_policy.values()) and not exempt_check_refs:
        raise ValueError(
            "exempt_historical_runs requires a git-backed repository with canonical main history"
        )
    for fam, exempt_entries in sorted(local_inplace_policy.items()):
        for entry in exempt_entries:
            ex_dir = (data_root / entry["run"]).resolve()
            if ex_dir not in validated_run_dirs:
                raise ValueError(
                    f"thresholds.distributed_inplace_independent_inv_first.{fam}.exempt_historical_runs "
                    f"references unrecorded or unvalidated run {entry['run']!r}"
                )
            try:
                ex_gates_bytes = _read_regular_bytes_nofollow(ex_dir / "gates.json")
            except OSError as exc:
                raise ValueError(
                    f"unreadable or non-regular gates.json in exempt historical run {ex_dir}: {exc}"
                ) from exc
            ex_gates_sha = hashlib.sha256(ex_gates_bytes).hexdigest()
            if ex_gates_sha != entry["gates_sha256"]:
                raise ValueError(
                    f"thresholds.distributed_inplace_independent_inv_first.{fam}.exempt_historical_runs "
                    f"gates_sha256 mismatch for {entry['run']!r}"
                )
            for cref in exempt_check_refs:
                verify_committed_exempt_historical_run(root, entry, committed_ref=cref)

    for (prof, sid), (t0_name, t0_ev_sha) in sorted(local_active.items()):
        act_dir = (data_root / prof / sid / t0_name).resolve()
        if act_dir not in validated_t0_dirs:
            raise ValueError(
                f"active_t0_baselines[{prof!r}][{sid!r}] references {act_dir}, which is not a "
                f"self-validated clean T0 ({local_t0_sha[:12]}) baseline run"
            )
        got_ev = compute_t0_evidence_sha256(act_dir)
        if got_ev != t0_ev_sha:
            raise ValueError(
                f"active_t0_baselines[{prof!r}][{sid!r}] evidence_sha256={t0_ev_sha} != {got_ev}"
            )

    if manifests:
        for page in pages:
            src = page_source(page)
            if src is None or src.resolve() not in validated_run_dirs:
                raise ValueError(
                    f"published report page {page} has no gate-validated run directory under data/results/ (source={src})"
                )
        if run_toolkit_checks:
            cg = subprocess.run(
                [sys.executable, "-m", "campaign_toolkit.check_generated", "--all"],
                cwd=str(root),
                check=False,
            )
            if cg.returncode != 0:
                raise ValueError("campaign_toolkit.check_generated --all failed")
            pr = subprocess.run(
                ["campaign-check-pin-recorded"],
                cwd=str(root),
                env={**dict(subprocess.os.environ), "CAMPAIGN_ROOT": str(root)},
                check=False,
            )
            if pr.returncode != 0:
                raise ValueError("campaign-check-pin-recorded failed")
    else:
        if pages:
            raise ValueError(
                f"published report pages exist without raw evidence under data/results/: {[str(p) for p in pages]}"
            )
        if run_toolkit_checks:
            print(
                "No recorded runs under data/results/ yet; verifying empty index and generated page checks."
            )
            cg = subprocess.run(
                [sys.executable, "-m", "campaign_toolkit.check_generated", "--all", "--no-index"],
                cwd=str(root),
                check=False,
            )
            if cg.returncode != 0:
                raise ValueError("campaign_toolkit.check_generated --all --no-index failed")
            gi = subprocess.run(
                [sys.executable, str(root / "scripts" / "gen_index.py"), "--write"],
                cwd=str(root),
                check=False,
            )
            if gi.returncode != 0:
                raise ValueError("scripts/gen_index.py --write failed")
            gd = subprocess.run(
                ["git", "-C", str(root), "diff", "--exit-code", "result/INDEX.md", "result/HISTORY.md"],
                check=False,
            )
            if gd.returncode != 0:
                raise ValueError("result/INDEX.md or result/HISTORY.md out of date")


def main(argv: list[str] | None = None) -> int:
    try:
        return _main_impl(argv)
    except Exception as exc:  # noqa: BLE001
        if _is_transient_checker_error(exc):
            print(f"checker execution error: {exc}\nVERDICT: ERROR", file=sys.stderr)
            return 3
        print(f"validation error: {exc}\nVERDICT: FAIL", file=sys.stderr)
        return 1


def _main_impl(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gates",
        default="benchmarks/t0-gates.yaml",
        help="Path to benchmarks/t0-gates.yaml",
    )
    parser.add_argument(
        "--baseline-run",
        help="Path to T0 baseline run directory (optional when --candidate-run is provided and T0 is pinned or resolvable)",
    )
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
    parser.add_argument(
        "--trusted-gates-ref",
        help="Optional git ref (e.g. origin/main) from which to load trusted benchmarks/t0-gates.yaml",
    )
    parser.add_argument(
        "--trusted-main-ref",
        help="Optional git ref for authoritative main first-parent T0 registration lineage (defaults to origin/main or main)",
    )
    parser.add_argument(
        "--trusted-active-t0-ref",
        help="Optional 40-hex commit on main's first-parent lineage pinning active_t0_baselines to an event snapshot",
    )
    parser.add_argument(
        "--allow-historical-active-t0",
        action="store_true",
        help="Validate historical committed candidate runs against their recorded T0 registration commit on main even after a newer 72h T0 refresh replaced active_t0_baselines",
    )
    args = parser.parse_args(argv)
    req_current_t0 = not bool(args.allow_historical_active_t0)

    gates_path = pathlib.Path(args.gates).resolve()
    repo_root = gates_path.parent.parent
    if not args.baseline_run and not args.candidate_run:
        sys.exit("ERROR: specify --baseline-run <dir> and/or --candidate-run <dir>")
    if args.baseline_run:
        base_dir = pathlib.Path(args.baseline_run)
        cand_dir = pathlib.Path(args.candidate_run) if args.candidate_run else base_dir
        base_gates = (
            pathlib.Path(args.baseline_gates) if args.baseline_gates else (base_dir / "gates.json")
        )
        if args.candidate_gates:
            cand_gates = pathlib.Path(args.candidate_gates)
        elif not args.candidate_run and args.baseline_gates:
            cand_gates = base_gates
        else:
            cand_gates = cand_dir / "gates.json"
    else:
        cand_dir = pathlib.Path(args.candidate_run)
        cand_gates = (
            pathlib.Path(args.candidate_gates) if args.candidate_gates else (cand_dir / "gates.json")
        )
        try:
            resolved = resolve_t0_baseline_run(
                repo_root,
                cand_dir,
                gates_path,
                require_pinned=True,
                candidate_gates_path=cand_gates,
                trusted_gates_ref=args.trusted_gates_ref,
                trusted_main_ref=args.trusted_main_ref,
                trusted_active_t0_ref=args.trusted_active_t0_ref,
                require_current_active_t0=req_current_t0,
            )
        except Exception as exc:  # noqa: BLE001
            if _is_transient_checker_error(exc):
                print(f"checker execution error: {exc}\nVERDICT: ERROR", file=sys.stderr)
                return 3
            print(f"validation error: {exc}\nVERDICT: FAIL", file=sys.stderr)
            return 1
        if resolved is None:
            print(
                f"validation error: no T0 baseline found for {cand_dir}\nVERDICT: FAIL",
                file=sys.stderr,
            )
            return 1
        base_dir = resolved
        if args.baseline_gates:
            base_gates = pathlib.Path(args.baseline_gates)
        elif base_dir.resolve() == cand_dir.resolve():
            base_gates = cand_gates
        else:
            base_gates = base_dir / "gates.json"

    try:
        waivers = load_waiver_patterns(cand_dir, list(args.allow_newly_skipped))
    except Exception as exc:  # noqa: BLE001
        if _is_transient_checker_error(exc):
            print(f"checker execution error: {exc}\nVERDICT: ERROR", file=sys.stderr)
            return 3
        print(f"validation error: {exc}\nVERDICT: FAIL", file=sys.stderr)
        return 1

    code, lines = evaluate(
        gates_path,
        base_dir,
        cand_dir,
        base_gates,
        cand_gates,
        allow_newly_skipped=waivers,
        repo_root=repo_root,
        trusted_gates_ref=args.trusted_gates_ref,
        trusted_main_ref=args.trusted_main_ref,
        trusted_active_t0_ref=args.trusted_active_t0_ref,
        require_current_active_t0=req_current_t0,
    )
    stream = sys.stdout if code == 0 else sys.stderr
    for line in lines:
        print(line, file=stream)
    return code


if __name__ == "__main__":
    sys.exit(main())
