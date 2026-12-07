#!/usr/bin/env python3
"""Gate-enforcing wrapper around `campaign_toolkit.publish_report`.

Accepts a single recorded run directory (matching `campaign_toolkit.publish_report`), and
refuses to publish unless `<run-dir>/gates.json`, `<run-dir>/binary-info.txt`,
`<run-dir>/pbench-launch`, `<run-dir>/Cargo.lock.resolved`, and `scripts/check_t0_gates.py`
pass against `T0` (or `T0` self-check when `<run-dir>` is at `T0`).

Concurrency model:
- Cooperative benchmark scripts (`publish_report.py`, `gen_index.py --write`, `record_run.py`,
  `record_gates.py`) coordinate via `target/publish_report.lock` (`LOCK_EX`), `<run-dir>`
  directory-inode `LOCK_EX`, and paired `T0` directory-inode `LOCK_SH`.
- Against uncoordinated processes that do not participate in `flock`, `renameat2` atomic
  compare-and-swap (`RENAME_NOREPLACE` / `RENAME_EXCHANGE`) prevents clobbering concurrent
  output edits under `result/`, and a final pre-commit verification re-checks `<run-dir>`,
  the paired `T0` baseline, and `premeasurement-pairings.jsonl` immediately before commit
  (any subsequent post-exit tampering is caught by `validate_repository_evidence` / CI).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import ctypes
import errno
import fcntl
import fnmatch
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import secrets
import signal
import stat
import subprocess
import sys
import tempfile

import yaml
from campaign_toolkit import campaign as toolkit_campaign_mod
from campaign_toolkit import descriptor
from campaign_toolkit import gen_index as toolkit_gen_index
from campaign_toolkit import jsonschema_lite
from campaign_toolkit import publish_report as toolkit_publish_mod
from campaign_toolkit import report_run as toolkit_report_run
from campaign_toolkit import validate_run as toolkit_validate_run
from campaign_toolkit.campaign import coverage_of, find_suite

_RENAME_NOREPLACE = 1 << 0
_RENAME_EXCHANGE = 1 << 1
_F_SETLEASE = getattr(fcntl, "F_SETLEASE", 1024)
_F_SETSIG = getattr(fcntl, "F_SETSIG", 10)
_LIBC = ctypes.CDLL(None, use_errno=True)
_LIBC_RENAMEAT2 = _LIBC.renameat2
_LIBC_RENAMEAT2.argtypes = [
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.c_uint,
]
_LIBC_RENAMEAT2.restype = ctypes.c_int


def _renameat2_dfd(
    src_dfd: int, src_name: str, dst_dfd: int, dst_name: str, flags: int
) -> None:
    rc = _LIBC_RENAMEAT2(
        src_dfd,
        os.fsencode(src_name),
        dst_dfd,
        os.fsencode(dst_name),
        flags,
    )
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), src_name, None, dst_name)


def _renameat2_same_dfd(dfd: int, src_name: str, dst_name: str, flags: int) -> None:
    _renameat2_dfd(dfd, src_name, dfd, dst_name, flags)


def _open_private_cas_dir(
    target_dfd: int,
    repo_root: pathlib.Path | None = None,
    checker=None,
) -> tuple[int, int, str, bool]:
    """Create and open a private `0700` per-invocation CAS scratch directory on the same
    filesystem as `target_dfd` (under `repo_root / 'target' / '.cas'` when on the same `st_dev`),
    so temporary/displaced slots never reside inside `result/`."""
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    target_dev = int(os.fstat(target_dfd).st_dev)
    cas_name = f"txn.{os.getpid()}.{secrets.token_hex(16)}"
    if repo_root is not None and checker is not None:
        raw_tdir = repo_root / "target"
        checker.reject_symlinks_along_path(raw_tdir, stop_at=repo_root.parent)
        raw_tdir.mkdir(parents=True, exist_ok=True)
        raw_cas_root = raw_tdir / ".cas"
        checker.reject_symlinks_along_path(raw_cas_root, stop_at=repo_root.parent)
        raw_cas_root.mkdir(mode=0o700, exist_ok=True)
        parent_dfd = os.open(str(raw_cas_root), dir_flags)
        if int(os.fstat(parent_dfd).st_dev) != target_dev:
            os.close(parent_dfd)
            raise OSError(
                errno.EXDEV,
                f"{raw_cas_root} and destination directory must reside on the same filesystem for atomic renameat2 exchange",
            )
        try:
            os.mkdir(cas_name, 0o700, dir_fd=parent_dfd)
            cas_dfd = os.open(cas_name, dir_flags, dir_fd=parent_dfd)
            return cas_dfd, parent_dfd, cas_name, True
        except BaseException:
            try:
                os.rmdir(cas_name, dir_fd=parent_dfd)
            except OSError:
                pass
            os.close(parent_dfd)
            raise

    local_cas_name = f".cas.{os.getpid()}.{secrets.token_hex(16)}"
    os.mkdir(local_cas_name, 0o700, dir_fd=target_dfd)
    try:
        cas_dfd = os.open(local_cas_name, dir_flags, dir_fd=target_dfd)
    except BaseException:
        try:
            os.rmdir(local_cas_name, dir_fd=target_dfd)
        except OSError:
            pass
        raise
    return cas_dfd, target_dfd, local_cas_name, False


def _close_private_cas_dir(
    cas_dfd: int,
    parent_dfd: int,
    cas_name: str,
    close_parent: bool,
) -> None:
    try:
        os.close(cas_dfd)
    finally:
        try:
            os.rmdir(cas_name, dir_fd=parent_dfd)
        except OSError:
            pass
        if close_parent:
            try:
                os.close(parent_dfd)
            except OSError:
                pass


class _StagedDisplayRunDir(os.PathLike[str]):
    """Routes file opens (`/` and `os.fspath`) to `staged_dir` while formatting
    `relative_to(repo_root)` as `display_rel` inside `campaign_toolkit.report_run.render`."""

    def __init__(
        self,
        staged_dir: pathlib.Path,
        display_rel: pathlib.Path,
        repo_root: pathlib.Path,
    ) -> None:
        self._staged_dir = staged_dir
        self._display_rel = display_rel
        self._repo_root = repo_root.resolve()

    def __fspath__(self) -> str:
        return str(self._staged_dir)

    def __str__(self) -> str:
        return str(self._staged_dir)

    def __truediv__(self, child: str | os.PathLike[str]) -> pathlib.Path:
        return self._staged_dir / child

    def relative_to(self, other: str | os.PathLike[str]) -> pathlib.Path:
        other_resolved = pathlib.Path(other).resolve()
        if other_resolved == self._repo_root:
            return self._display_rel
        return (self._repo_root / self._display_rel).relative_to(other_resolved)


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


def _acquire_publish_output_lock(repo_root: pathlib.Path, checker) -> int:
    target_dir = repo_root / "target"
    checker.reject_symlinks_along_path(target_dir, stop_at=repo_root.parent)
    target_dir.mkdir(parents=True, exist_ok=True)
    lock_path = target_dir / "publish_report.lock"
    checker.reject_symlinks_along_path(lock_path, stop_at=repo_root.parent)
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    lfd = os.open(str(lock_path), flags, 0o644)
    try:
        st = os.fstat(lfd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, f"non-regular publish lock file: {lock_path}")
        fcntl.flock(lfd, fcntl.LOCK_EX)
        return lfd
    except BaseException:
        os.close(lfd)
        raise


def _parse_and_validate_campaign_descriptor(
    repo_root: pathlib.Path,
    raw_cpath: pathlib.Path,
    raw_ctxt: str,
) -> descriptor.Descriptor:
    try:
        data = yaml.safe_load(raw_ctxt)
    except yaml.YAMLError as exc:
        raise ValueError(f"{raw_cpath} is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{raw_cpath} does not hold a mapping")
    schema_path = descriptor.schemas_dir() / "campaign.schema.json"
    schema = yaml.safe_load(schema_path.read_text(encoding="utf-8"))
    try:
        jsonschema_lite.validate(data, schema)
    except jsonschema_lite.ValidationError as exc:
        raise ValueError(f"{raw_cpath}: {exc.json_path}: {exc.message}") from exc
    return descriptor.Descriptor(repo_root, data, raw_cpath)


def _set_root_nofollow(repo_root: pathlib.Path, checker) -> descriptor.Descriptor:
    """Load and validate `benchmarks/campaign.yaml` strictly via `O_NOFOLLOW | O_NONBLOCK`
    + `S_ISREG` without calling `descriptor.load_descriptor`'s blocking `Path.read_text()`."""
    checker.reject_symlinks_along_path(repo_root)
    raw_cpath = repo_root / "benchmarks" / "campaign.yaml"
    checker.reject_symlinks_along_path(raw_cpath, stop_at=repo_root.parent)
    try:
        raw_ctxt = checker._read_regular_utf8_nofollow(raw_cpath)
    except FileNotFoundError as exc:
        raise ValueError(f"{raw_cpath} not found; a campaign needs its descriptor") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"unreadable or non-regular {raw_cpath}: {exc}") from exc
    desc_obj = _parse_and_validate_campaign_descriptor(
        repo_root, raw_cpath, raw_ctxt
    )
    descriptor._current = desc_obj
    return desc_obj


@contextlib.contextmanager
def _nofollow_toolkit_io_guard(
    repo_root: pathlib.Path,
    checker,
    *,
    manifest_overrides: dict[pathlib.Path, dict] | None = None,
    preloaded_file_bytes: dict[pathlib.Path, bytes] | None = None,
    snapshot_domains: tuple[pathlib.Path, ...] = (),
    snapshot_extern_gits: set[pathlib.Path] | None = None,
    snapshot_resolved_pins: dict[tuple[str, pathlib.Path], str] | None = None,
    snapshot_invalidating_distances: (
        dict[tuple[pathlib.Path, str, str, tuple[str, ...]], int | None] | None
    ) = None,
    snapshot_checkout_states: dict[pathlib.Path, tuple[object, ...]] | None = None,
):
    """Patch `campaign_toolkit` path resolver, directory/existence enumerators, and
    YAML/pin/page/profile/declaration readers in-scope so no workspace file read inside
    `descriptor`, `campaign`, `gen_index`, `report_run`, or `validate_run` follows symlinks,
    blocks on FIFOs, or observes live filesystem drift outside `preloaded_file_bytes`."""
    norm_overrides: dict[pathlib.Path, dict] = {
        pathlib.Path(os.path.abspath(str(k))): v
        for k, v in (manifest_overrides or {}).items()
    }
    norm_preloaded: dict[pathlib.Path, bytes] | None = (
        {
            pathlib.Path(os.path.abspath(str(k))): v
            for k, v in preloaded_file_bytes.items()
        }
        if preloaded_file_bytes is not None
        else None
    )
    norm_domains: tuple[pathlib.Path, ...] = tuple(
        pathlib.Path(os.path.abspath(str(d))) for d in snapshot_domains
    )
    norm_ext_gits: set[pathlib.Path] = {
        pathlib.Path(os.path.abspath(str(g)))
        for g in (snapshot_extern_gits or set())
    }
    norm_res_pins: dict[tuple[str, pathlib.Path], str] = {
        (pv, pathlib.Path(os.path.abspath(str(co)))): rv
        for (pv, co), rv in (snapshot_resolved_pins or {}).items()
    }
    norm_inv_dists: (
        dict[tuple[pathlib.Path, str, str, tuple[str, ...]], int | None] | None
    ) = (
        {
            (
                pathlib.Path(os.path.abspath(str(co))),
                str(meas),
                str(ref),
                tuple(str(x) for x in pts),
            ): dist_val
            for (co, meas, ref, pts), dist_val in snapshot_invalidating_distances.items()
        }
        if snapshot_invalidating_distances is not None
        else None
    )
    norm_co_states: dict[pathlib.Path, tuple[object, ...]] = {
        pathlib.Path(os.path.abspath(str(co))): st_tup
        for co, st_tup in (snapshot_checkout_states or {}).items()
    }

    def _in_dom(abs_p: pathlib.Path) -> bool:
        return any(
            abs_p == dom or abs_p.is_relative_to(dom) for dom in norm_domains
        )

    def _read_bytes(p: pathlib.Path) -> bytes:
        abs_p = pathlib.Path(os.path.abspath(str(p)))
        if norm_preloaded is not None and (
            abs_p in norm_preloaded or _in_dom(abs_p)
        ):
            if abs_p not in norm_preloaded:
                raise FileNotFoundError(
                    errno.ENOENT, "No such file in snapshot", str(p)
                )
            raw_b = norm_preloaded[abs_p]
            if raw_b == b"\x00DIR\x00":
                raise IsADirectoryError(errno.EISDIR, "Is a directory", str(p))
            return raw_b
        checker.reject_symlinks_along_path(p, stop_at=repo_root.parent)
        return checker._read_regular_bytes_nofollow(p)

    def _read_utf8(p: pathlib.Path) -> str:
        return _read_bytes(p).decode("utf-8", errors="strict")

    def safe_descriptor_resolve(self_desc, relative: str) -> pathlib.Path:
        extern_rels = {
            str((self_desc.identity(ident) or {}).get("extern_dir") or "")
            for ident in self_desc.identities
        }
        raw_p = self_desc.root / relative
        if relative in extern_rels:
            return raw_p.resolve()
        checker.reject_symlinks_along_path(raw_p, stop_at=repo_root.parent)
        if os.path.lexists(raw_p) and os.path.isdir(raw_p):
            checker.reject_symlinks_in_subtree(raw_p, stop_at=repo_root.parent)
        return pathlib.Path(os.path.abspath(str(raw_p)))

    def safe_load(path) -> dict:
        p = pathlib.Path(path)
        abs_p = pathlib.Path(os.path.abspath(str(p)))
        if abs_p in norm_overrides:
            return copy.deepcopy(norm_overrides[abs_p])
        raw_txt = _read_utf8(p)
        doc = yaml.safe_load(raw_txt)
        if not isinstance(doc, dict):
            raise ValueError(f"{p}: expected YAML mapping")
        return doc

    def safe_page_source(page) -> pathlib.Path | None:
        p = pathlib.Path(page)
        raw_txt = _read_utf8(p)
        first = raw_txt.splitlines()[0] if raw_txt else ""
        found = re.match(r"<!-- generated from (\S+)/report\.md by ", first)
        if not found:
            return None
        rel_src = found.group(1)
        if ".." in pathlib.PurePosixPath(rel_src).parts or rel_src.startswith("/"):
            raise ValueError(
                f"{p}: page source header contains invalid relative path {rel_src!r}"
            )
        return pathlib.Path(os.path.abspath(str(descriptor.root() / rel_src)))

    def safe_reference_rev(pin) -> str:
        p = pathlib.Path(pin)
        raw_txt = _read_utf8(p)
        value = ""
        for line in raw_txt.splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                value = line
        return value

    def safe_descriptor_profiles(self_desc) -> list:
        raw_rel = str(self_desc.data["profiles_file"])
        raw_pf = self_desc.root / raw_rel
        raw_txt = _read_utf8(raw_pf)
        declared = yaml.safe_load(raw_txt)
        if not isinstance(declared, dict) or not isinstance(
            declared.get("profiles"), list
        ):
            raise ValueError(f"{raw_pf}: expected mapping with 'profiles' list")
        return [
            descriptor.shared_profile(entry) if isinstance(entry, str) else entry
            for entry in declared["profiles"]
        ]

    def safe_declaration_drifted(m_arg, sfile_arg) -> bool:
        rec = m_arg.get("suite_sha256")
        if not rec:
            return True
        sf = pathlib.Path(sfile_arg)
        cur = hashlib.sha256(_read_bytes(sf)).hexdigest()
        return descriptor.current().canonical_suite_sha(rec) != cur

    def safe_recorded_declaration(d_arg, m_arg):
        want = m_arg.get("suite_sha256")
        if not want:
            return None
        cur_sp = d_arg.suite_path(m_arg["suite_id"])
        try:
            cur_bytes = _read_bytes(cur_sp)
        except FileNotFoundError:
            cur_bytes = None
        if cur_bytes is not None and hashlib.sha256(cur_bytes).hexdigest() == want:
            doc = yaml.safe_load(cur_bytes.decode("utf-8", errors="strict"))
            if not isinstance(doc, dict):
                raise ValueError(f"{cur_sp}: expected YAML mapping")
            return doc
        names = d_arg.suite_names(d_arg.canonical_suite(m_arg["suite_id"]))
        paths = [
            (d_arg.suites_dir / f"{nm}.yaml").relative_to(d_arg.root).as_posix()
            for nm in names
        ]
        for commit in toolkit_report_run._git_lines(
            d_arg, "log", "--all", "--format=%H", "--", *paths
        ):
            for rel_p in paths:
                blob = toolkit_report_run._git_blob(d_arg, commit, rel_p)
                if blob is not None and hashlib.sha256(blob).hexdigest() == want:
                    return yaml.safe_load(blob)
        return None

    orig_desc_resolve = descriptor.Descriptor.resolve
    orig_desc_profiles = descriptor.Descriptor.profiles
    orig_gi_load = toolkit_gen_index.load
    orig_gi_psrc = toolkit_gen_index.page_source
    orig_gi_ref = toolkit_gen_index.reference_rev
    orig_gi_res_pin = toolkit_gen_index.resolve_pin
    orig_gi_inv_dist = toolkit_gen_index.invalidating_distance
    orig_cm_load = toolkit_campaign_mod.load
    orig_cm_psrc = toolkit_campaign_mod.page_source
    orig_rr_load = toolkit_report_run.load
    orig_rr_rec_decl = toolkit_report_run.recorded_declaration
    orig_vr_load = toolkit_validate_run.load
    orig_vr_drifted = toolkit_validate_run.declaration_drifted
    orig_path_exists = pathlib.Path.exists
    orig_path_is_dir = pathlib.Path.is_dir
    orig_path_glob = pathlib.Path.glob
    orig_path_resolve = pathlib.Path.resolve
    root_abs = pathlib.Path(os.path.abspath(str(repo_root)))
    protected_prefixes: tuple[pathlib.Path, ...] = (
        *norm_domains,
        root_abs / "benchmarks",
        root_abs / "pins",
    )

    def _in_protected(abs_p: pathlib.Path) -> bool:
        return any(
            abs_p == pref or abs_p.is_relative_to(pref)
            for pref in protected_prefixes
        )

    def _verify_all_checkout_states_unchanged() -> None:
        for k_co, want_co in norm_co_states.items():
            if _probe_live_checkout_state(k_co) != want_co:
                raise ValueError(
                    f"checkout {k_co} changed concurrently during index collection"
                )

    def safe_resolve_pin(pin_value, checkout, url=None):
        co_abs = pathlib.Path(os.path.abspath(str(checkout)))
        if norm_preloaded is not None and norm_domains:
            _verify_all_checkout_states_unchanged()
            key = (str(pin_value), co_abs)
            if key not in norm_res_pins:
                raise ValueError(
                    f"pin {key!r} missing from pre-verified index snapshot"
                )
            return norm_res_pins[key]
        if norm_preloaded is not None and (str(pin_value), co_abs) in norm_res_pins:
            return norm_res_pins[(str(pin_value), co_abs)]
        return orig_gi_res_pin(pin_value, checkout, url)

    def _probe_live_checkout_state(co_path: pathlib.Path) -> tuple[object, ...]:
        raw_abs = pathlib.Path(os.path.abspath(str(co_path)))
        if not os.path.lexists(raw_abs):
            return ("absent",)
        raw_lst = os.lstat(raw_abs)
        res_abs = pathlib.Path(os.path.abspath(str(orig_path_resolve(raw_abs))))
        if not os.path.lexists(res_abs):
            return ("dangling", int(raw_lst.st_dev), int(raw_lst.st_ino))
        res_lst = os.lstat(res_abs)
        git_p = res_abs / ".git"
        if not orig_path_exists(git_p):
            return (
                "no_git",
                int(raw_lst.st_dev),
                int(raw_lst.st_ino),
                int(res_lst.st_dev),
                int(res_lst.st_ino),
            )
        git_lst = os.lstat(git_p)
        head_proc = subprocess.run(
            ["git", "-C", str(res_abs), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        head_sha = head_proc.stdout.strip() if head_proc.returncode == 0 else ""
        return (
            "git",
            int(raw_lst.st_dev),
            int(raw_lst.st_ino),
            int(res_lst.st_dev),
            int(res_lst.st_ino),
            int(git_lst.st_dev),
            int(git_lst.st_ino),
            head_sha,
        )

    def safe_invalidating_distance(checkout, measured, reference, paths):
        co_abs = pathlib.Path(os.path.abspath(str(checkout)))
        if norm_inv_dists is not None and norm_domains:
            _verify_all_checkout_states_unchanged()
            key = (
                co_abs,
                str(measured),
                str(reference),
                tuple(str(x) for x in (paths or ())),
            )
            if key not in norm_inv_dists:
                raise ValueError(
                    f"invalidating_distance {key!r} missing from pre-verified index snapshot"
                )
            return norm_inv_dists[key]
        return orig_gi_inv_dist(checkout, measured, reference, paths)

    def _verify_live_entry_matches_snapshot(abs_p: pathlib.Path) -> None:
        assert norm_preloaded is not None
        if abs_p.name in ("INDEX.md", toolkit_gen_index.HISTORY_NAME) and any(
            abs_p.parent == dom for dom in norm_domains
        ):
            return
        in_snap = abs_p in norm_preloaded
        live_lex = os.path.lexists(abs_p)
        if in_snap != live_lex:
            raise ValueError(
                f"concurrent filesystem mutation at {abs_p} during index collection"
            )
        if in_snap:
            lst = os.lstat(abs_p)
            if stat.S_ISLNK(lst.st_mode):
                raise ValueError(
                    f"symbolic link is forbidden in benchmark evidence tree: {abs_p}"
                )
            sval = norm_preloaded[abs_p]
            if sval == b"\x00DIR\x00":
                if not stat.S_ISDIR(lst.st_mode):
                    raise ValueError(
                        f"directory {abs_p} changed mode concurrently during index collection"
                    )
            elif not stat.S_ISREG(lst.st_mode):
                raise ValueError(
                    f"file {abs_p} became non-regular during index collection"
                )

    def safe_path_exists(self_p: pathlib.Path) -> bool:
        if norm_preloaded is not None:
            abs_p = pathlib.Path(os.path.abspath(str(self_p)))
            if abs_p in norm_ext_gits:
                want_git = norm_preloaded.get(abs_p) == b"\x00GIT_PRESENT\x00"
                if orig_path_exists(self_p) != want_git:
                    raise ValueError(
                        f"checkout {abs_p} changed concurrently during index collection"
                    )
                return want_git
            if _in_dom(abs_p):
                _verify_live_entry_matches_snapshot(abs_p)
                return abs_p in norm_preloaded
        return orig_path_exists(self_p)

    def safe_path_is_dir(self_p: pathlib.Path) -> bool:
        if norm_preloaded is not None:
            abs_p = pathlib.Path(os.path.abspath(str(self_p)))
            if _in_dom(abs_p) and abs_p not in norm_ext_gits:
                _verify_live_entry_matches_snapshot(abs_p)
                return norm_preloaded.get(abs_p) == b"\x00DIR\x00"
        return orig_path_is_dir(self_p)

    def safe_path_glob(self_p: pathlib.Path, pattern: str):
        if norm_preloaded is not None:
            base_abs = pathlib.Path(os.path.abspath(str(self_p)))
            if _in_dom(base_abs) and "**" not in pathlib.PurePosixPath(pattern).parts:
                _verify_live_entry_matches_snapshot(base_abs)
                pat_parts = pathlib.PurePosixPath(pattern).parts
                matched: list[pathlib.Path] = []
                for cand_abs in sorted(norm_preloaded):
                    if cand_abs == base_abs or not cand_abs.is_relative_to(base_abs):
                        continue
                    rel_parts = cand_abs.relative_to(base_abs).parts
                    if len(rel_parts) == len(pat_parts) and all(
                        fnmatch.fnmatchcase(rp, pp)
                        for rp, pp in zip(rel_parts, pat_parts)
                    ):
                        _verify_live_entry_matches_snapshot(cand_abs)
                        matched.append(cand_abs)
                live_matched = {
                    pathlib.Path(os.path.abspath(str(lp)))
                    for lp in orig_path_glob(self_p, pattern)
                    if not lp.name.startswith(".")
                    and not (
                        lp.name in ("INDEX.md", toolkit_gen_index.HISTORY_NAME)
                        and any(
                            pathlib.Path(os.path.abspath(str(lp))).parent == dom
                            for dom in norm_domains
                        )
                    )
                }
                if live_matched != set(matched):
                    raise ValueError(
                        f"concurrent directory entry mutation under {base_abs} matching {pattern!r} during index collection"
                    )
                return iter(matched)
        return orig_path_glob(self_p, pattern)

    def safe_path_resolve(
        self_p: pathlib.Path, strict: bool = False
    ) -> pathlib.Path:
        abs_p = pathlib.Path(os.path.abspath(str(self_p)))
        if _in_protected(abs_p):
            checker.reject_symlinks_along_path(abs_p, stop_at=root_abs.parent)
            if norm_preloaded is not None and _in_dom(abs_p):
                cur_chk = abs_p
                while _in_dom(cur_chk):
                    _verify_live_entry_matches_snapshot(cur_chk)
                    if cur_chk.parent == cur_chk:
                        break
                    cur_chk = cur_chk.parent
                if strict and abs_p not in norm_preloaded:
                    raise FileNotFoundError(
                        errno.ENOENT,
                        "No such file or directory in snapshot",
                        str(self_p),
                    )
                return abs_p
            if strict and not os.path.lexists(abs_p):
                raise FileNotFoundError(
                    errno.ENOENT, "No such file or directory", str(self_p)
                )
            return abs_p
        return orig_path_resolve(self_p, strict=strict)

    descriptor.Descriptor.resolve = safe_descriptor_resolve  # type: ignore[method-assign]
    descriptor.Descriptor.profiles = safe_descriptor_profiles  # type: ignore[method-assign]
    toolkit_gen_index.load = safe_load
    toolkit_gen_index.page_source = safe_page_source
    toolkit_gen_index.reference_rev = safe_reference_rev
    toolkit_gen_index.resolve_pin = safe_resolve_pin
    toolkit_gen_index.invalidating_distance = safe_invalidating_distance
    toolkit_campaign_mod.load = safe_load
    toolkit_campaign_mod.page_source = safe_page_source
    toolkit_report_run.load = safe_load
    toolkit_report_run.recorded_declaration = safe_recorded_declaration
    toolkit_validate_run.load = safe_load
    toolkit_validate_run.declaration_drifted = safe_declaration_drifted
    if norm_preloaded is not None and norm_domains:
        pathlib.Path.exists = safe_path_exists  # type: ignore[method-assign]
        pathlib.Path.is_dir = safe_path_is_dir  # type: ignore[method-assign]
        pathlib.Path.glob = safe_path_glob  # type: ignore[method-assign]
        pathlib.Path.resolve = safe_path_resolve  # type: ignore[method-assign]
    try:
        yield
    finally:
        if norm_preloaded is not None and norm_domains:
            pathlib.Path.exists = orig_path_exists  # type: ignore[method-assign]
            pathlib.Path.is_dir = orig_path_is_dir  # type: ignore[method-assign]
            pathlib.Path.glob = orig_path_glob  # type: ignore[method-assign]
            pathlib.Path.resolve = orig_path_resolve  # type: ignore[method-assign]
        descriptor.Descriptor.resolve = orig_desc_resolve  # type: ignore[method-assign]
        descriptor.Descriptor.profiles = orig_desc_profiles  # type: ignore[method-assign]
        toolkit_gen_index.load = orig_gi_load
        toolkit_gen_index.page_source = orig_gi_psrc
        toolkit_gen_index.reference_rev = orig_gi_ref
        toolkit_gen_index.resolve_pin = orig_gi_res_pin
        toolkit_gen_index.invalidating_distance = orig_gi_inv_dist
        toolkit_campaign_mod.load = orig_cm_load
        toolkit_campaign_mod.page_source = orig_cm_psrc
        toolkit_report_run.load = orig_rr_load
        toolkit_report_run.recorded_declaration = orig_rr_rec_decl
        toolkit_validate_run.load = orig_vr_load
        toolkit_validate_run.declaration_drifted = orig_vr_drifted


def _safe_published_full_from_bytes(
    prev_page_bytes: bytes | None,
    suite: dict,
    repo_root: pathlib.Path,
    checker,
) -> bool | None:
    if prev_page_bytes is None:
        return None
    try:
        txt = prev_page_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return None
    first = txt.splitlines()[0] if txt else ""
    found = re.match(r"<!-- generated from (\S+)/report\.md by ", first)
    if not found:
        return None
    src_rel = found.group(1).rstrip("/")
    if ".." in pathlib.PurePosixPath(src_rel).parts:
        return None
    src_manifest_path = repo_root / src_rel / "run.yaml"
    try:
        checker.reject_symlinks_along_path(src_manifest_path, stop_at=repo_root.parent)
        raw_m = checker._read_regular_utf8_nofollow(src_manifest_path)
        m_doc = yaml.safe_load(raw_m)
    except (FileNotFoundError, ValueError, OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    if not isinstance(m_doc, dict):
        return None
    return coverage_of(suite, m_doc) == "full"


def _open_or_create_result_dirs_nofollow(
    repo_root: pathlib.Path,
    checker,
    rel_subdirs: tuple[str, ...] = (),
) -> tuple[list[int], list[tuple[int, str, tuple[int, int]]]]:
    """Open `(repo_root, result, *rel_subdirs)` step-by-step with `O_DIRECTORY | O_NOFOLLOW`,
    creating missing directories via `dir_fd` and recording newly created `(parent_dfd_idx, name, dev_ino)`
    tuples so rollback can prune them strictly by `dir_fd` + inode without following symlinks."""
    checker.reject_symlinks_along_path(repo_root)
    raw_result = repo_root / "result"
    checker.reject_symlinks_along_path(raw_result, stop_at=repo_root.parent)
    if os.path.lexists(raw_result):
        if os.path.islink(raw_result) or not os.path.isdir(raw_result):
            raise ValueError(f"expected non-symlink result directory: {raw_result}")
        checker.reject_symlinks_in_subtree(raw_result, stop_at=repo_root.parent)

    dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    dfds: list[int] = []
    created: list[tuple[int, str, tuple[int, int]]] = []
    try:
        root_dfd = os.open(str(repo_root), dir_flags)
        dfds.append(root_dfd)
        for part in ("result", *rel_subdirs):
            if part in ("", ".", "..") or "/" in part or "\\" in part:
                raise ValueError(f"invalid result subdirectory component {part!r}")
            parent_idx = len(dfds) - 1
            parent_dfd = dfds[parent_idx]
            made_here = False
            try:
                nxt_dfd = os.open(part, dir_flags, dir_fd=parent_dfd)
            except FileNotFoundError:
                os.mkdir(part, 0o755, dir_fd=parent_dfd)
                made_here = True
                nxt_dfd = os.open(part, dir_flags, dir_fd=parent_dfd)
            dfds.append(nxt_dfd)
            if made_here:
                nst = os.fstat(nxt_dfd)
                created.append((parent_idx, part, (int(nst.st_dev), int(nst.st_ino))))
        return dfds, created
    except BaseException:
        for fd in reversed(dfds):
            try:
                os.close(fd)
            except OSError:
                pass
        raise


def _close_result_dfds_with_optional_prune(
    dfds: list[int],
    created: list[tuple[int, str, tuple[int, int]]],
    *,
    prune_created: bool,
) -> None:
    if prune_created:
        for parent_idx, part, exp_di in reversed(created):
            parent_dfd = dfds[parent_idx]
            try:
                cst = os.stat(part, dir_fd=parent_dfd, follow_symlinks=False)
                if (int(cst.st_dev), int(cst.st_ino)) == exp_di and stat.S_ISDIR(
                    cst.st_mode
                ):
                    os.rmdir(part, dir_fd=parent_dfd)
            except OSError:
                pass
    for fd in reversed(dfds):
        try:
            os.close(fd)
        except OSError:
            pass


def _read_regular_with_stat_at_dfd(
    dfd: int, name: str
) -> tuple[bytes, tuple[int, int]] | None:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(name, flags, dir_fd=dfd)
    except FileNotFoundError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(
                errno.EINVAL, f"expected regular file, got mode {oct(st.st_mode)}: {name}"
            )
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks), (int(st.st_dev), int(st.st_ino))
    finally:
        os.close(fd)


def _read_regular_at_dfd(dfd: int, name: str) -> bytes | None:
    res = _read_regular_with_stat_at_dfd(dfd, name)
    return None if res is None else res[0]


def _open_temp_at_dfd(dfd: int, basename: str, tag: str) -> tuple[str, int]:
    tmp_name = f".{basename}.{tag}.{os.getpid()}.{secrets.token_hex(8)}"
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
    )
    tfd = os.open(tmp_name, flags, 0o644, dir_fd=dfd)
    return tmp_name, tfd


def _write_and_close_temp_fd(
    tfd: int, label: str, data: bytes
) -> tuple[int, int]:
    try:
        view = memoryview(data)
        while view:
            written = os.write(tfd, view)
            if written <= 0:
                raise OSError(errno.EIO, f"short write to {label}")
            view = view[written:]
        os.fsync(tfd)
        st = os.fstat(tfd)
        return (int(st.st_dev), int(st.st_ino))
    finally:
        os.close(tfd)


def _stage_temp_bytes_at_dfd(
    dfd: int, basename: str, data: bytes, tag: str
) -> tuple[str, tuple[int, int]]:
    tmp_name, tfd = _open_temp_at_dfd(dfd, basename, tag)
    try:
        di = _write_and_close_temp_fd(tfd, tmp_name, data)
        return tmp_name, di
    except BaseException:
        try:
            os.unlink(tmp_name, dir_fd=dfd)
        except OSError:
            pass
        raise


def _try_leased_match_and_unlink_at_dfd(
    dfd: int,
    tmp_name: str,
    owned_states: set[tuple[bytes, tuple[int, int]]],
) -> bool:
    """Acquire a Linux kernel `F_RDLCK` lease with `F_SETSIG = SIGURG` (ignored by default,
    succeeding alongside concurrent read-only viewers while failing immediately with `EAGAIN`
    if ANY writable FD is open on that inode and blocking new writers while held), verify
    `(bytes, (st_dev, st_ino)) in owned_states` inside private `0700` `dfd`, and `unlink`."""
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        rfd = os.open(tmp_name, flags, dir_fd=dfd)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    leased = False
    try:
        st = os.fstat(rfd)
        if not stat.S_ISREG(st.st_mode):
            return False
        try:
            fcntl.fcntl(rfd, _F_SETSIG, signal.SIGURG)
            fcntl.fcntl(rfd, _F_SETLEASE, fcntl.F_RDLCK)
            leased = True
        except OSError:
            return False
        chunks: list[bytes] = []
        while True:
            chunk = os.read(rfd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        cur_state = (b"".join(chunks), (int(st.st_dev), int(st.st_ino)))
        if cur_state not in owned_states:
            return False
        dent_st = os.stat(tmp_name, dir_fd=dfd, follow_symlinks=False)
        if (int(dent_st.st_dev), int(dent_st.st_ino)) != cur_state[1]:
            return False
        os.unlink(tmp_name, dir_fd=dfd)
        return True
    except OSError:
        return False
    finally:
        if leased:
            try:
                fcntl.fcntl(rfd, _F_SETLEASE, fcntl.F_UNLCK)
            except OSError:
                pass
        os.close(rfd)


def _cleanup_temp_or_preserve_foreign_at_dfd(
    dfd: int,
    tmp_name: str,
    sbname: str,
    owned_states: set[tuple[bytes, tuple[int, int]]],
    *,
    target_dfd: int | None = None,
) -> None:
    """Unlink `(dfd, tmp_name)` ONLY if it is a regular file with zero open writers (`F_RDLCK`
    lease) whose `(bytes, (st_dev, st_ino))` is in `owned_states`; if an external file, open
    writer, or in-place external edit was displaced into `tmp_name`, preserve it under a
    recoverable sibling name in `target_dfd` instead of unlinking user data."""
    eff_target_dfd = dfd if target_dfd is None else target_dfd
    try:
        os.stat(tmp_name, dir_fd=dfd, follow_symlinks=False)
    except FileNotFoundError:
        return
    except OSError:
        return
    if _try_leased_match_and_unlink_at_dfd(dfd, tmp_name, owned_states):
        return
    pres_name = f"{sbname}.preserved-external.{os.getpid()}.{secrets.token_hex(4)}"
    try:
        _renameat2_dfd(dfd, tmp_name, eff_target_dfd, pres_name, _RENAME_NOREPLACE)
        print(
            f"WARNING: preserved concurrent external file as {pres_name}",
            file=sys.stderr,
        )
    except OSError:
        print(
            f"WARNING: preserved concurrent external file in place as {tmp_name}",
            file=sys.stderr,
        )


def _atomic_cas_install_at_dfd(
    dfd: int,
    sbname: str,
    new_tmp: str,
    new_di: tuple[int, int],
    new_bytes: bytes,
    prev_state: tuple[bytes, tuple[int, int]] | None,
    *,
    cas_dfd: int | None = None,
) -> None:
    """Atomically install `(cas_dfd, new_tmp)` onto `(dfd, sbname)` via `renameat2` only if
    `(dfd, sbname)` has not been created, deleted, replaced, edited in-place, or held open
    for writing since `prev_state`."""
    eff_cas_dfd = dfd if cas_dfd is None else cas_dfd
    if prev_state is None:
        _renameat2_dfd(eff_cas_dfd, new_tmp, dfd, sbname, _RENAME_NOREPLACE)
        return

    prev_b, prev_di = prev_state
    owned_states = {(new_bytes, new_di)}
    _renameat2_dfd(eff_cas_dfd, new_tmp, dfd, sbname, _RENAME_EXCHANGE)
    if _try_leased_match_and_unlink_at_dfd(eff_cas_dfd, new_tmp, {(prev_b, prev_di)}):
        return

    # Concurrent external edit/replacement or open writer FD detected on displaced entry:
    # swap the external file back onto sbname unless a newer external edit arrived on sbname.
    try:
        _renameat2_dfd(eff_cas_dfd, new_tmp, dfd, sbname, _RENAME_EXCHANGE)
        if not _try_leased_match_and_unlink_at_dfd(
            eff_cas_dfd, new_tmp, owned_states
        ):
            after_rev = None
            try:
                after_rev = _read_regular_with_stat_at_dfd(eff_cas_dfd, new_tmp)
            except OSError:
                after_rev = None
            if after_rev not in owned_states:
                # A second external replacement or in-place edit arrived after our first swap;
                # keep the newest external state at sbname and preserve the earlier one below.
                _renameat2_dfd(eff_cas_dfd, new_tmp, dfd, sbname, _RENAME_EXCHANGE)
    except OSError:
        pass
    _cleanup_temp_or_preserve_foreign_at_dfd(
        eff_cas_dfd, new_tmp, sbname, owned_states, target_dfd=dfd
    )
    raise OSError(
        errno.EAGAIN,
        f"concurrent external modification or open writer detected on {sbname}",
    )


def _atomic_cas_rollback_at_dfd(
    dfd: int,
    sbname: str,
    exp_di: tuple[int, int],
    exp_bytes: bytes,
    prev_state: tuple[bytes, tuple[int, int]] | None,
    bak_entry: tuple[str, tuple[int, int]] | None,
    *,
    cas_dfd: int | None = None,
) -> None:
    """Atomically roll back `(dfd, sbname)` via `renameat2` ONLY if it still holds our untouched
    `(exp_bytes, exp_di)` (allowing concurrent read-only viewers via `F_RDLCK`, keeping rollback
    effective if our untouched inode was merely opened for writing, and restoring genuine external
    edits under single or multi-way races)."""
    if prev_state is None:
        owned_new = {(exp_bytes, exp_di)}
        created_local_cas: tuple[int, int, str, bool] | None = None
        eff_cas_dfd = cas_dfd
        if eff_cas_dfd is None:
            try:
                created_local_cas = _open_private_cas_dir(dfd)
                eff_cas_dfd = created_local_cas[0]
            except OSError:
                eff_cas_dfd = dfd
        park_tmp = f".{sbname}.park.{os.getpid()}.{secrets.token_hex(8)}"
        try:
            try:
                _renameat2_dfd(dfd, sbname, eff_cas_dfd, park_tmp, _RENAME_NOREPLACE)
            except FileNotFoundError:
                return
            except OSError:
                return
            if _try_leased_match_and_unlink_at_dfd(eff_cas_dfd, park_tmp, owned_new):
                return
            parked = None
            try:
                parked = _read_regular_with_stat_at_dfd(eff_cas_dfd, park_tmp)
            except OSError:
                parked = None
            if parked == (exp_bytes, exp_di):
                # Our uncommitted file was untouched, only opened by an external writer without
                # writing yet: keep sbname rolled back (absent) and preserve the open inode.
                _cleanup_temp_or_preserve_foreign_at_dfd(
                    eff_cas_dfd, park_tmp, sbname, owned_new, target_dfd=dfd
                )
                return
            try:
                _renameat2_dfd(eff_cas_dfd, park_tmp, dfd, sbname, _RENAME_NOREPLACE)
            except OSError:
                _cleanup_temp_or_preserve_foreign_at_dfd(
                    eff_cas_dfd, park_tmp, sbname, owned_new, target_dfd=dfd
                )
        finally:
            if created_local_cas is not None:
                _close_private_cas_dir(*created_local_cas)
        return

    if bak_entry is None:
        return
    eff_cas_dfd = dfd if cas_dfd is None else cas_dfd
    prev_b, _ = prev_state
    bak_tmp, bak_di = bak_entry
    owned_states = {(exp_bytes, exp_di), (prev_b, bak_di)}
    try:
        _renameat2_dfd(eff_cas_dfd, bak_tmp, dfd, sbname, _RENAME_EXCHANGE)
    except OSError:
        _cleanup_temp_or_preserve_foreign_at_dfd(
            eff_cas_dfd, bak_tmp, sbname, owned_states, target_dfd=dfd
        )
        return
    if _try_leased_match_and_unlink_at_dfd(
        eff_cas_dfd, bak_tmp, {(exp_bytes, exp_di)}
    ):
        return
    displaced = None
    try:
        displaced = _read_regular_with_stat_at_dfd(eff_cas_dfd, bak_tmp)
    except OSError:
        displaced = None
    if displaced == (exp_bytes, exp_di):
        # Our rejected output was untouched on disk (only held open by a writer without
        # writing yet): keep prev_b rolled back at sbname and preserve the open inode.
        _cleanup_temp_or_preserve_foreign_at_dfd(
            eff_cas_dfd, bak_tmp, sbname, {(exp_bytes, exp_di)}, target_dfd=dfd
        )
        return
    # Genuine external modification landed on sbname after our write; restore the external file!
    try:
        _renameat2_dfd(eff_cas_dfd, bak_tmp, dfd, sbname, _RENAME_EXCHANGE)
        if not _try_leased_match_and_unlink_at_dfd(
            eff_cas_dfd, bak_tmp, owned_states
        ):
            after_rev2 = None
            try:
                after_rev2 = _read_regular_with_stat_at_dfd(eff_cas_dfd, bak_tmp)
            except OSError:
                after_rev2 = None
            if after_rev2 not in owned_states:
                # A second external replacement or in-place edit arrived between the two exchanges;
                # keep the newest external state at sbname and preserve the earlier one below.
                _renameat2_dfd(eff_cas_dfd, bak_tmp, dfd, sbname, _RENAME_EXCHANGE)
    except OSError:
        pass
    _cleanup_temp_or_preserve_foreign_at_dfd(
        eff_cas_dfd, bak_tmp, sbname, owned_states, target_dfd=dfd
    )


def _snapshot_result_markdown_pages_nofollow(
    repo_root: pathlib.Path,
    checker,
    *,
    result_rel: str = "result",
    out_dir_nodes: set[pathlib.Path] | None = None,
) -> dict[pathlib.Path, bytes]:
    """Snapshot all non-index `.md` pages under `repo_root / result_rel` via `O_NOFOLLOW | O_NONBLOCK`
    so concurrent deletion, modification, or addition of *any* published page is detected."""
    raw_result = repo_root / result_rel
    checker.reject_symlinks_along_path(raw_result, stop_at=repo_root.parent)
    if not os.path.lexists(raw_result):
        return {}
    if os.path.islink(raw_result) or not os.path.isdir(raw_result):
        raise ValueError(f"expected non-symlink result directory: {raw_result}")
    checker.reject_symlinks_in_subtree(raw_result, stop_at=repo_root.parent)
    res_abs = pathlib.Path(os.path.abspath(str(raw_result)))
    blobs: dict[pathlib.Path, bytes] = {}
    for dirpath, dirnames, filenames in os.walk(raw_result, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        filenames.sort()
        if out_dir_nodes is not None:
            out_dir_nodes.add(pathlib.Path(os.path.abspath(dirpath)))
        for fname in filenames:
            if fname.startswith(".") or not fname.endswith(".md"):
                continue
            p = pathlib.Path(dirpath) / fname
            abs_p = pathlib.Path(os.path.abspath(str(p)))
            if abs_p.parent == res_abs and fname in (
                "INDEX.md",
                toolkit_gen_index.HISTORY_NAME,
            ):
                continue
            blobs[abs_p] = checker._read_regular_bytes_nofollow(p)
    return blobs


def _snapshot_checkout_identity_tuple(raw_ext: pathlib.Path) -> tuple[object, ...]:
    raw_abs = pathlib.Path(os.path.abspath(str(raw_ext)))
    if not os.path.lexists(raw_abs):
        return ("absent",)
    raw_lst = os.lstat(raw_abs)
    res_abs = pathlib.Path(os.path.abspath(str(raw_abs.resolve())))
    if not os.path.lexists(res_abs):
        return ("dangling", int(raw_lst.st_dev), int(raw_lst.st_ino))
    res_lst = os.lstat(res_abs)
    git_p = res_abs / ".git"
    if not git_p.exists():
        return (
            "no_git",
            int(raw_lst.st_dev),
            int(raw_lst.st_ino),
            int(res_lst.st_dev),
            int(res_lst.st_ino),
        )
    git_lst = os.lstat(git_p)
    head_proc = subprocess.run(
        ["git", "-C", str(res_abs), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    head_sha = head_proc.stdout.strip() if head_proc.returncode == 0 else ""
    return (
        "git",
        int(raw_lst.st_dev),
        int(raw_lst.st_ino),
        int(res_lst.st_dev),
        int(res_lst.st_ino),
        int(git_lst.st_dev),
        int(git_lst.st_ino),
        head_sha,
    )


def _snapshot_index_inputs_nofollow(
    repo_root: pathlib.Path,
    checker,
    *,
    extra_manifests: list[dict] | None = None,
    out_invalidating_distances: (
        dict[tuple[pathlib.Path, str, str, tuple[str, ...]], int | None] | None
    ) = None,
    out_checkout_states: dict[pathlib.Path, tuple[object, ...]] | None = None,
) -> tuple[
    dict[pathlib.Path, bytes],
    dict[pathlib.Path, bytes],
    descriptor.Descriptor,
    tuple[pathlib.Path, ...],
    set[pathlib.Path],
    dict[tuple[str, pathlib.Path], str],
]:
    """Snapshot every workspace input read by `campaign_toolkit.gen_index.collect()` —
    `benchmarks/campaign.yaml`, `benchmarks/profiles.yaml`, `benchmarks/suites/*.yaml`,
    `pins/*`, all directory nodes and `run.yaml` manifests under `data_dir`, identity
    checkout `.git` availability and resolved pin commit, and all non-index `.md` pages under
    `result_dir` — strictly via `O_NOFOLLOW | O_NONBLOCK` + `S_ISREG`, returning the validated
    `Descriptor` and snapshot lookup tables."""
    checker.reject_symlinks_along_path(repo_root)
    inputs: dict[pathlib.Path, bytes] = {}

    raw_bench = repo_root / "benchmarks"
    checker.reject_symlinks_along_path(raw_bench, stop_at=repo_root.parent)
    if os.path.lexists(raw_bench):
        if os.path.islink(raw_bench) or not os.path.isdir(raw_bench):
            raise ValueError(f"expected non-symlink benchmarks directory: {raw_bench}")
        checker.reject_symlinks_in_subtree(raw_bench, stop_at=repo_root.parent)
    raw_camp = raw_bench / "campaign.yaml"
    try:
        camp_bytes = checker._read_regular_bytes_nofollow(raw_camp)
        camp_txt = camp_bytes.decode("utf-8", errors="strict")
    except FileNotFoundError as exc:
        raise ValueError(
            f"{raw_camp} not found; a campaign needs its descriptor"
        ) from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"unreadable or non-regular {raw_camp}: {exc}") from exc
    inputs[pathlib.Path(os.path.abspath(str(raw_camp)))] = camp_bytes
    desc_obj = _parse_and_validate_campaign_descriptor(
        repo_root, raw_camp, camp_txt
    )
    camp_doc = desc_obj.data

    prof_rel = str(camp_doc.get("profiles_file") or "benchmarks/profiles.yaml")
    raw_prof = repo_root / prof_rel
    checker.reject_symlinks_along_path(raw_prof, stop_at=repo_root.parent)
    inputs[pathlib.Path(os.path.abspath(str(raw_prof)))] = (
        checker._read_regular_bytes_nofollow(raw_prof)
    )

    suites_rel = str(camp_doc.get("suites_dir") or "benchmarks/suites")
    raw_suites = repo_root / suites_rel
    suites_abs = pathlib.Path(os.path.abspath(str(raw_suites)))
    checker.reject_symlinks_along_path(raw_suites, stop_at=repo_root.parent)
    suite_inv_paths: set[tuple[str, ...]] = set()
    if os.path.lexists(raw_suites):
        if os.path.islink(raw_suites) or not os.path.isdir(raw_suites):
            raise ValueError(f"expected non-symlink suites directory: {raw_suites}")
        checker.reject_symlinks_in_subtree(raw_suites, stop_at=repo_root.parent)
        inputs[suites_abs] = b"\x00DIR\x00"
        for sname in sorted(os.listdir(raw_suites)):
            if sname.endswith(".yaml") and not sname.startswith("."):
                sp = raw_suites / sname
                sp_bytes = checker._read_regular_bytes_nofollow(sp)
                inputs[pathlib.Path(os.path.abspath(str(sp)))] = sp_bytes
                sdoc = yaml.safe_load(sp_bytes.decode("utf-8", errors="strict"))
                if isinstance(sdoc, dict):
                    suite_inv_paths.add(
                        tuple(str(x) for x in (sdoc.get("invalidated_by") or ()))
                    )

    raw_pins = repo_root / "pins"
    checker.reject_symlinks_along_path(raw_pins, stop_at=repo_root.parent)
    if os.path.lexists(raw_pins):
        if os.path.islink(raw_pins) or not os.path.isdir(raw_pins):
            raise ValueError(f"expected non-symlink pins directory: {raw_pins}")
        checker.reject_symlinks_in_subtree(raw_pins, stop_at=repo_root.parent)
        for dirpath, dirnames, filenames in os.walk(raw_pins, followlinks=False):
            dirnames.sort()
            filenames.sort()
            for fn in filenames:
                if fn.startswith("."):
                    continue
                pp = pathlib.Path(dirpath) / fn
                inputs[pathlib.Path(os.path.abspath(str(pp)))] = (
                    checker._read_regular_bytes_nofollow(pp)
                )

    extern_gits: set[pathlib.Path] = set()
    resolved_pins: dict[tuple[str, pathlib.Path], str] = {}
    ident_checkouts: dict[str, tuple[str, pathlib.Path, pathlib.Path, bool, pathlib.Path]] = {}
    for ident_name in desc_obj.identities:
        ident_cfg = desc_obj.identity(ident_name)
        if not isinstance(ident_cfg, dict):
            continue
        pin_val = ""
        pin_rel = ident_cfg.get("pin_file")
        if pin_rel:
            pin_p = repo_root / str(pin_rel)
            checker.reject_symlinks_along_path(pin_p, stop_at=repo_root.parent)
            pin_bytes = checker._read_regular_bytes_nofollow(pin_p)
            inputs[pathlib.Path(os.path.abspath(str(pin_p)))] = pin_bytes
            for ln in pin_bytes.decode("utf-8", errors="strict").splitlines():
                cleaned = ln.split("#", 1)[0].strip()
                if cleaned:
                    pin_val = cleaned
        ext_rel = ident_cfg.get("extern_dir")
        if ext_rel:
            raw_ext = repo_root / str(ext_rel)
            raw_ext_abs = pathlib.Path(os.path.abspath(str(raw_ext)))
            raw_ext_git = pathlib.Path(os.path.abspath(str(raw_ext / ".git")))
            resolved_ext = pathlib.Path(os.path.abspath(str(raw_ext.resolve())))
            ext_git = pathlib.Path(os.path.abspath(str(resolved_ext / ".git")))
            extern_gits.add(ext_git)
            extern_gits.add(raw_ext_git)
            has_ext_git = ext_git.exists()
            co_state = _snapshot_checkout_identity_tuple(raw_ext_abs)
            res_co_state = _snapshot_checkout_identity_tuple(resolved_ext)
            if out_checkout_states is not None:
                out_checkout_states[raw_ext_abs] = co_state
                out_checkout_states[resolved_ext] = res_co_state
            git_marker = (
                b"\x00GIT_PRESENT\x00" if has_ext_git else b"\x00GIT_ABSENT\x00"
            )
            inputs[ext_git] = git_marker
            inputs[raw_ext_git] = git_marker
            inputs[
                pathlib.Path(
                    os.path.abspath(str(ext_git / f"__checkout_state__{ident_name}"))
                )
            ] = json.dumps(co_state).encode("utf-8")
            resolved_pin_val = str(
                toolkit_gen_index.resolve_pin(
                    pin_val, resolved_ext if has_ext_git else None, ident_cfg.get("url")
                )
            )
            resolved_pins[(pin_val, resolved_ext)] = resolved_pin_val
            resolved_pins[(pin_val, raw_ext_abs)] = resolved_pin_val
            inputs[
                pathlib.Path(
                    os.path.abspath(
                        str(ext_git / f"__resolved_pin__{ident_name}")
                    )
                )
            ] = resolved_pin_val.encode("utf-8")
            ident_checkouts[ident_name] = (
                pin_val,
                raw_ext_abs,
                resolved_ext,
                has_ext_git,
                ext_git,
            )

    data_rel = str(
        camp_doc.get("data_dir")
        or (camp_doc.get("paths") or {}).get("data_dir")
        or "data/results"
    )
    raw_data = repo_root / data_rel
    data_abs = pathlib.Path(os.path.abspath(str(raw_data)))
    checker.reject_symlinks_along_path(raw_data, stop_at=repo_root.parent)
    on_disk_manifests: list[dict] = []
    if os.path.lexists(raw_data):
        if os.path.islink(raw_data) or not os.path.isdir(raw_data):
            raise ValueError(f"expected non-symlink data directory: {raw_data}")
        checker.reject_symlinks_in_subtree(raw_data, stop_at=repo_root.parent)
        for dirpath, dirnames, filenames in os.walk(raw_data, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            filenames.sort()
            inputs[pathlib.Path(os.path.abspath(dirpath))] = b"\x00DIR\x00"
            if "run.yaml" in filenames:
                mf = pathlib.Path(dirpath) / "run.yaml"
                mf_bytes = checker._read_regular_bytes_nofollow(mf)
                inputs[pathlib.Path(os.path.abspath(str(mf)))] = mf_bytes
                mdoc = yaml.safe_load(mf_bytes.decode("utf-8", errors="strict"))
                if isinstance(mdoc, dict):
                    on_disk_manifests.append(mdoc)

    for ident_name, (
        pin_val,
        raw_ext_abs,
        resolved_ext,
        has_ext_git,
        ext_git,
    ) in sorted(ident_checkouts.items()):
        if not (has_ext_git and pin_val):
            continue
        disk_commits: set[str] = set()
        extra_commits: set[str] = set()
        for m_item in on_disk_manifests:
            c_val = (
                (m_item.get("library") or {}).get("commit")
                if ident_name == "library"
                else (m_item.get("upstream") or {}).get("commit")
            )
            if isinstance(c_val, str) and c_val:
                disk_commits.add(c_val)
        for m_item in extra_manifests or ():
            c_val = (
                (m_item.get("library") or {}).get("commit")
                if ident_name == "library"
                else (m_item.get("upstream") or {}).get("commit")
            )
            if isinstance(c_val, str) and c_val:
                extra_commits.add(c_val)
        disk_dist_records: list[tuple[str, tuple[str, ...], int | None]] = []
        for m_sha in sorted(disk_commits | extra_commits):
            for pts in sorted(suite_inv_paths):
                dist_v = toolkit_gen_index.invalidating_distance(
                    resolved_ext, m_sha, pin_val, list(pts)
                )
                if m_sha in disk_commits:
                    disk_dist_records.append((m_sha, pts, dist_v))
                if out_invalidating_distances is not None:
                    out_invalidating_distances[(raw_ext_abs, m_sha, pin_val, pts)] = (
                        dist_v
                    )
                    out_invalidating_distances[(resolved_ext, m_sha, pin_val, pts)] = (
                        dist_v
                    )
        inputs[
            pathlib.Path(
                os.path.abspath(str(ext_git / f"__inv_distances__{ident_name}"))
            )
        ] = json.dumps(disk_dist_records).encode("utf-8")

    result_rel = str(
        camp_doc.get("result_dir")
        or (camp_doc.get("paths") or {}).get("result_dir")
        or "result"
    )
    result_abs = pathlib.Path(os.path.abspath(str(repo_root / result_rel)))
    result_dirs: set[pathlib.Path] = set()
    page_blobs = _snapshot_result_markdown_pages_nofollow(
        repo_root, checker, result_rel=result_rel, out_dir_nodes=result_dirs
    )
    for rdir_abs in sorted(result_dirs):
        inputs[rdir_abs] = b"\x00DIR\x00"
    inputs.update(page_blobs)
    domains = (suites_abs, data_abs, result_abs)
    return inputs, page_blobs, desc_obj, domains, extern_gits, resolved_pins


def _verify_index_links_against_snapshot(
    text: str,
    raw_result: pathlib.Path,
    page_blobs: dict[pathlib.Path, bytes],
) -> None:
    res_abs = pathlib.Path(os.path.abspath(str(raw_result)))
    for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", text):
        if target.startswith(("http://", "https://", "#")):
            continue
        rel_target = target.split("#", 1)[0]
        if not rel_target:
            continue
        if ".." in pathlib.PurePosixPath(rel_target).parts:
            raise ValueError(
                f"parent traversal link {target!r} in rendered result index"
            )
        if rel_target in ("INDEX.md", toolkit_gen_index.HISTORY_NAME):
            continue
        t_abs = pathlib.Path(os.path.abspath(str(res_abs / rel_target)))
        if t_abs not in page_blobs:
            raise ValueError(
                f"broken or unverified link {target!r} in rendered result index"
            )


def render_index_and_history(
    repo_root: pathlib.Path,
    checker=None,
    *,
    manifest_overrides: dict[pathlib.Path, dict] | None = None,
    required_published_sources: dict[str, pathlib.Path] | None = None,
    required_present_pages: set[str] | None = None,
    out_indexed_page_blobs: dict[pathlib.Path, bytes] | None = None,
    out_indexed_input_blobs: dict[pathlib.Path, bytes] | None = None,
) -> tuple[bytes, bytes]:
    """Render `result/INDEX.md` and `result/HISTORY.md` in memory while reading every YAML,
    profile, pin, and page header strictly via `O_NOFOLLOW | O_NONBLOCK` + `S_ISREG`."""
    eff_checker = checker or load_gate_checker(repo_root)
    snap_inv_dists: dict[
        tuple[pathlib.Path, str, str, tuple[str, ...]], int | None
    ] = {}
    snap_co_states: dict[pathlib.Path, tuple[object, ...]] = {}
    (
        pre_input_blobs,
        pre_page_blobs,
        snap_desc,
        snap_domains,
        snap_ext_gits,
        snap_res_pins,
    ) = _snapshot_index_inputs_nofollow(
        repo_root,
        eff_checker,
        extra_manifests=list((manifest_overrides or {}).values()),
        out_invalidating_distances=snap_inv_dists,
        out_checkout_states=snap_co_states,
    )
    raw_result = repo_root / str(
        snap_desc.data.get("result_dir")
        or (snap_desc.data.get("paths") or {}).get("result_dir")
        or "result"
    )
    descriptor._current = snap_desc
    with _nofollow_toolkit_io_guard(
        repo_root,
        eff_checker,
        manifest_overrides=manifest_overrides,
        preloaded_file_bytes=pre_input_blobs,
        snapshot_domains=snap_domains,
        snapshot_extern_gits=snap_ext_gits,
        snapshot_resolved_pins=snap_res_pins,
        snapshot_invalidating_distances=snap_inv_dists,
        snapshot_checkout_states=snap_co_states,
    ):
        found = toolkit_gen_index.collect()
        declared = found["declared"]
        references = found["references"]
        resolved = found["resolved"]
        pages = found["pages"]
        published = [p for p in pages if p["page"]]
        by_page = {str(p["page"]): p for p in published}
        for req_page_rel, req_run_dir in (required_published_sources or {}).items():
            entry = by_page.get(req_page_rel)
            want_abs = pathlib.Path(os.path.abspath(str(req_run_dir)))
            got_abs = (
                pathlib.Path(os.path.abspath(str(entry["run_dir"])))
                if entry is not None and entry.get("run_dir") is not None
                else None
            )
            if entry is None or entry.get("unattributed") or got_abs != want_abs:
                raise ValueError(
                    f"published page {req_page_rel!r} for {req_run_dir} missing or unattributed "
                    "in collected index (concurrent run.yaml or page mutation)"
                )
        for req_page_rel in sorted(required_present_pages or set()):
            if req_page_rel not in by_page:
                raise ValueError(
                    f"existing published page {req_page_rel!r} disappeared from collected index"
                )
        missing = toolkit_gen_index.unmeasured(published, declared)
        stamps = [p["timestamp"] for p in published]
        generated = max(stamps) if stamps else "none"
        text = toolkit_gen_index.render(
            published, declared, references, generated, resolved
        )
        history_text = toolkit_gen_index.render_history(
            published, declared, references, generated, resolved
        )
    post_input_blobs, post_page_blobs, *_ = _snapshot_index_inputs_nofollow(
        repo_root, eff_checker
    )
    if post_input_blobs != pre_input_blobs or post_page_blobs != pre_page_blobs:
        raise ValueError(
            "index inputs or published pages changed concurrently during index rendering"
        )
    _verify_index_links_against_snapshot(text, raw_result, post_page_blobs)
    _verify_index_links_against_snapshot(history_text, raw_result, post_page_blobs)
    if out_indexed_page_blobs is not None:
        out_indexed_page_blobs.clear()
        out_indexed_page_blobs.update(post_page_blobs)
    if out_indexed_input_blobs is not None:
        out_indexed_input_blobs.clear()
        out_indexed_input_blobs.update(post_input_blobs)
    return text.encode("utf-8"), history_text.encode("utf-8")


def write_index_and_history_locked(repo_root: pathlib.Path, checker) -> int:
    """Regenerate `result/INDEX.md` and `result/HISTORY.md` atomically while holding
    `publish_report.lock`, using FD-pinned `renameat2` CAS install and rollback."""
    try:
        d = _set_root_nofollow(repo_root, checker)
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    raw_result_root = repo_root / "result"
    index_path = d.index_path
    hist_path = toolkit_gen_index.history_path()
    try:
        dfds, created_dirs = _open_or_create_result_dirs_nofollow(repo_root, checker)
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    committed_ok = False
    try:
        result_dfd = dfds[1]
        resolved_result = pathlib.Path(os.path.abspath(str(raw_result_root)))
        for out_p, want_name in ((index_path, "INDEX.md"), (hist_path, "HISTORY.md")):
            out_abs = pathlib.Path(os.path.abspath(str(out_p)))
            if out_abs.parent != resolved_result or out_abs.name != want_name:
                print(
                    f"ERROR: unexpected index output path {out_p} outside {raw_result_root}/{want_name}",
                    file=sys.stderr,
                )
                return 1

        tracked_names = ("INDEX.md", "HISTORY.md")
        try:
            prev_states = {
                bname: _read_regular_with_stat_at_dfd(result_dfd, bname)
                for bname in tracked_names
            }
        except OSError as exc:
            print(f"ERROR: unreadable or non-regular index output: {exc}", file=sys.stderr)
            return 1

        indexed_input_blobs: dict[pathlib.Path, bytes] = {}
        try:
            idx_bytes, hist_bytes = render_index_and_history(
                repo_root, checker, out_indexed_input_blobs=indexed_input_blobs
            )
        except (
            OSError,
            ValueError,
            RuntimeError,
            SystemExit,
            UnicodeDecodeError,
            yaml.YAMLError,
        ) as exc:
            print(f"ERROR: failed to render result index: {exc}", file=sys.stderr)
            return 1

        try:
            cas_dfd, cas_parent_dfd, cas_dirname, close_cas_parent = (
                _open_private_cas_dir(result_dfd, repo_root, checker)
            )
        except (ValueError, OSError) as exc:
            print(f"ERROR: failed to create CAS staging directory: {exc}", file=sys.stderr)
            return 1

        new_payloads = {"INDEX.md": idx_bytes, "HISTORY.md": hist_bytes}
        bak_staged: dict[str, tuple[str, tuple[int, int]]] = {}
        new_staged: dict[str, tuple[str, tuple[int, int]]] = {}
        replaced_names: list[str] = []
        try:
            for bname, pstate in prev_states.items():
                if pstate is not None:
                    bak_staged[bname] = _stage_temp_bytes_at_dfd(
                        cas_dfd, bname, pstate[0], "bak"
                    )
            for bname, payload in new_payloads.items():
                new_staged[bname] = _stage_temp_bytes_at_dfd(
                    cas_dfd, bname, payload, "new"
                )
            for bname in tracked_names:
                n_tmp, n_di = new_staged[bname]
                replaced_names.append(bname)
                _atomic_cas_install_at_dfd(
                    result_dfd,
                    bname,
                    n_tmp,
                    n_di,
                    new_payloads[bname],
                    prev_states[bname],
                    cas_dfd=cas_dfd,
                )
                new_staged[bname] = ("", n_di)

            try:
                checker.reject_symlinks_along_path(
                    raw_result_root, stop_at=repo_root.parent
                )
                checker.reject_symlinks_in_subtree(
                    raw_result_root, stop_at=repo_root.parent
                )
                res_lst = os.lstat(raw_result_root)
                res_fd_st = os.fstat(result_dfd)
                if (int(res_lst.st_dev), int(res_lst.st_ino)) != (
                    int(res_fd_st.st_dev),
                    int(res_fd_st.st_ino),
                ):
                    raise ValueError(
                        f"result directory {raw_result_root} was replaced concurrently"
                    )
                got_idx = _read_regular_at_dfd(result_dfd, "INDEX.md")
                got_hist = _read_regular_at_dfd(result_dfd, "HISTORY.md")
                got_inputs, _, got_desc, *_ = _snapshot_index_inputs_nofollow(
                    repo_root, checker
                )
                for out_p2, want_name2 in (
                    (got_desc.index_path, "INDEX.md"),
                    (res_abs_check := resolved_result / "HISTORY.md", "HISTORY.md"),
                ):
                    out_abs2 = pathlib.Path(os.path.abspath(str(out_p2)))
                    if out_abs2.parent != resolved_result or out_abs2.name != want_name2:
                        raise ValueError(
                            f"index output path {out_p2} changed concurrently"
                        )
            except (ValueError, OSError) as exc:
                print(
                    f"ERROR: result index mutated or directory swapped during write ({exc}); rolling back",
                    file=sys.stderr,
                )
                return 1
            if (
                got_idx != idx_bytes
                or got_hist != hist_bytes
                or got_inputs != indexed_input_blobs
            ):
                print(
                    f"ERROR: result index or indexed inputs diverged concurrently under {raw_result_root}; rolling back",
                    file=sys.stderr,
                )
                return 1

            committed_ok = True
            for bname in tracked_names:
                print(f"wrote result/{bname}")
            return 0
        except OSError as exc:
            print(f"ERROR: failed to write result index atomically: {exc}", file=sys.stderr)
            return 1
        finally:
            if committed_ok:
                for bname, (b_tmp, b_di) in bak_staged.items():
                    pstate = prev_states[bname]
                    if pstate is not None:
                        _cleanup_temp_or_preserve_foreign_at_dfd(
                            cas_dfd,
                            b_tmp,
                            bname,
                            {(pstate[0], b_di)},
                            target_dfd=result_dfd,
                        )
            else:
                for bname in reversed(replaced_names):
                    _, exp_di = new_staged[bname]
                    _atomic_cas_rollback_at_dfd(
                        result_dfd,
                        bname,
                        exp_di,
                        new_payloads[bname],
                        prev_states[bname],
                        bak_staged.pop(bname, None),
                        cas_dfd=cas_dfd,
                    )
                for bname, (b_tmp, b_di) in bak_staged.items():
                    pstate = prev_states[bname]
                    if pstate is not None:
                        _cleanup_temp_or_preserve_foreign_at_dfd(
                            cas_dfd,
                            b_tmp,
                            bname,
                            {(pstate[0], b_di)},
                            target_dfd=result_dfd,
                        )
            for bname, (n_tmp, n_di) in new_staged.items():
                if n_tmp:
                    owned_n = {(new_payloads[bname], n_di)}
                    pstate_n = prev_states[bname]
                    if pstate_n is not None:
                        owned_n.add(pstate_n)
                    _cleanup_temp_or_preserve_foreign_at_dfd(
                        cas_dfd,
                        n_tmp,
                        bname,
                        owned_n,
                        target_dfd=result_dfd,
                    )
            _close_private_cas_dir(
                cas_dfd, cas_parent_dfd, cas_dirname, close_cas_parent
            )
    finally:
        _close_result_dfds_with_optional_prune(
            dfds, created_dirs, prune_created=not committed_ok
        )


def enforce_t0_gates(
    root: pathlib.Path,
    argv: list[str],
    *,
    out_verified_snapshot: dict[str, object] | None = None,
) -> int:
    try:
        run_dir = parse_publish_run_dir(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1

    if not run_dir.is_dir() or run_dir.is_symlink():
        print(f"ERROR: expected non-symlink run directory, got {run_dir}", file=sys.stderr)
        return 1
    checker = load_gate_checker(root)
    try:
        checker.reject_symlinks_along_path(run_dir)
        checker.reject_symlinks_in_subtree(run_dir)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    pinned_run_dir = run_dir.resolve()
    manifest_path = pinned_run_dir / "run.yaml"
    try:
        manifest_raw_bytes = checker._read_regular_bytes_nofollow(manifest_path)
        manifest_raw_txt = manifest_raw_bytes.decode("utf-8", errors="strict")
    except FileNotFoundError:
        print(f"ERROR: missing {manifest_path}", file=sys.stderr)
        return 1
    except (OSError, UnicodeDecodeError) as exc:
        print(f"ERROR: unreadable or non-regular {manifest_path}: {exc}", file=sys.stderr)
        return 1

    gates_yaml = root / "benchmarks" / "t0-gates.yaml"
    trusted_ref: str | None = None
    trusted_main_ref: str | None = None
    wt_t0_sha: str | None = None
    if (root / ".git").exists():
        try:
            trusted_main_ref = checker.resolve_trusted_main_ref(root)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        trusted_ref = trusted_main_ref
        try:
            wt_cfg = yaml.safe_load(checker._read_regular_utf8_nofollow(gates_yaml))
            wt_t0_sha, _, _ = checker.validate_gates_config(wt_cfg, gates_yaml)
        except (OSError, UnicodeDecodeError, ValueError, yaml.YAMLError) as exc:
            print(f"ERROR: invalid {gates_yaml}: {exc}", file=sys.stderr)
            return 1
    try:
        cfg, gsrc = checker.load_gates_config_dict(
            gates_yaml, root, trusted_gates_ref=trusted_ref
        )
        t0_sha, _, _ = checker.validate_gates_config(cfg, gsrc)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if wt_t0_sha is not None and wt_t0_sha != t0_sha:
        print(
            f"ERROR: working-tree {gates_yaml} baseline_commit={wt_t0_sha} differs from "
            f"trusted main baseline_commit={t0_sha}",
            file=sys.stderr,
        )
        return 1

    manifest = yaml.safe_load(manifest_raw_txt)
    if not isinstance(manifest, dict):
        print(f"ERROR: {manifest_path}: expected YAML mapping", file=sys.stderr)
        return 1
    lib_commit = (manifest.get("library") or {}).get("commit")
    is_t0 = lib_commit == t0_sha
    base_dir_fd: int | None = None
    base_dir_di: tuple[int, int] | None = None
    transfer_base_fd = False
    try:
        if is_t0:
            base_dir = pinned_run_dir
        else:
            try:
                base_dir = checker.resolve_t0_baseline_run(
                    root,
                    pinned_run_dir,
                    gates_yaml,
                    require_pinned=True,
                    cand_manifest_override=manifest,
                    trusted_gates_ref=trusted_ref,
                    trusted_main_ref=trusted_main_ref,
                )
            except ValueError as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1
            if base_dir is None:
                print(
                    f"ERROR: cannot publish non-T0 run {pinned_run_dir} without a pre-pinned T0 ({t0_sha[:12]}) baseline",
                    file=sys.stderr,
                )
                return 1
            try:
                checker.reject_symlinks_along_path(base_dir)
                checker.reject_symlinks_in_subtree(base_dir)
                base_dir_fd = os.open(
                    str(base_dir),
                    os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0),
                )
                fcntl.flock(base_dir_fd, fcntl.LOCK_SH)
                bfst = os.fstat(base_dir_fd)
                base_dir_di = (int(bfst.st_dev), int(bfst.st_ino))
                pinned_base_dir = base_dir.resolve()
                blst = os.lstat(pinned_base_dir)
                if (int(blst.st_dev), int(blst.st_ino)) != base_dir_di:
                    print(
                        f"ERROR: paired T0 baseline {base_dir} changed concurrently before gate evaluation",
                        file=sys.stderr,
                    )
                    return 1
                base_dir = pinned_base_dir
            except (ValueError, OSError) as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1

        waiver_opt_snap: dict[str, bytes | None] = {}
        try:
            waivers = checker.load_waiver_patterns(
                pinned_run_dir, out_waiver_bytes=waiver_opt_snap
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

        verified_base_blobs: dict[str, bytes] = {}
        verified_base_opt_blobs: dict[str, bytes | None] = {}
        verified_cand_blobs: dict[str, bytes] = {}
        verified_opt_blobs: dict[str, bytes | None] = {}
        verified_ledger_snap: dict[str, object] = {}
        code, lines = checker.evaluate(
            gates_yaml,
            base_dir,
            pinned_run_dir,
            base_dir / "gates.json",
            pinned_run_dir / "gates.json",
            allow_newly_skipped=waivers,
            repo_root=root,
            trusted_gates_ref=trusted_ref,
            trusted_main_ref=trusted_main_ref,
            out_baseline_blobs=verified_base_blobs,
            out_baseline_optional_blobs=verified_base_opt_blobs,
            out_candidate_blobs=verified_cand_blobs,
            out_candidate_optional_blobs=verified_opt_blobs,
            out_pairing_ledger_snapshot=verified_ledger_snap,
        )
        if code != 0:
            print(
                f"ERROR: T0 gate check rejected publication of {run_dir}:",
                file=sys.stderr,
            )
            for line in lines:
                print(f"  {line}", file=sys.stderr)
            return code
        if verified_cand_blobs.get("run.yaml") != manifest_raw_bytes:
            print(
                f"ERROR: {manifest_path} changed concurrently during T0 gate evaluation; refusing publication",
                file=sys.stderr,
            )
            return 1
        verified_opt_blobs.update(waiver_opt_snap)
        for opt_k, opt_v in verified_opt_blobs.items():
            if opt_v is not None:
                verified_cand_blobs[opt_k] = opt_v
        if out_verified_snapshot is not None:
            out_verified_snapshot["checker"] = checker
            out_verified_snapshot["pinned_run_dir"] = pinned_run_dir
            out_verified_snapshot["manifest"] = manifest
            out_verified_snapshot["cand_blobs"] = verified_cand_blobs
            out_verified_snapshot["cand_optional_blobs"] = verified_opt_blobs
            out_verified_snapshot["is_t0"] = is_t0
            out_verified_snapshot["base_dir"] = base_dir
            out_verified_snapshot["base_dir_fd"] = base_dir_fd
            out_verified_snapshot["base_dir_di"] = base_dir_di
            out_verified_snapshot["base_blobs"] = verified_base_blobs
            out_verified_snapshot["base_optional_blobs"] = verified_base_opt_blobs
            out_verified_snapshot["ledger_snapshot"] = verified_ledger_snap
            out_verified_snapshot["gates_yaml"] = gates_yaml
            out_verified_snapshot["t0_sha"] = t0_sha
            out_verified_snapshot["trusted_ref"] = trusted_ref
            out_verified_snapshot["trusted_main_ref"] = trusted_main_ref
            transfer_base_fd = True
        return 0
    finally:
        if not transfer_base_fd and base_dir_fd is not None:
            try:
                fcntl.flock(base_dir_fd, fcntl.LOCK_UN)
            finally:
                os.close(base_dir_fd)


def main(argv: list[str] | None = None, root: pathlib.Path | None = None) -> int:
    repo_root = (root or pathlib.Path(__file__).resolve().parent.parent).resolve()
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        raw_run_dir = parse_publish_run_dir(args)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1
    checker = load_gate_checker(repo_root)
    try:
        checker.reject_symlinks_along_path(raw_run_dir)
        if os.path.lexists(raw_run_dir) and os.path.isdir(raw_run_dir):
            checker.reject_symlinks_in_subtree(raw_run_dir)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    try:
        pub_lock_fd = _acquire_publish_output_lock(repo_root, checker)
    except (ValueError, OSError) as exc:
        print(
            f"ERROR: failed to acquire publication lock in {repo_root}: {exc}",
            file=sys.stderr,
        )
        return 1
    try:
        try:
            dir_fd = os.open(
                str(raw_run_dir), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            )
        except OSError as exc:
            print(
                f"ERROR: expected non-symlink run directory, got {raw_run_dir} ({exc})",
                file=sys.stderr,
            )
            return 1
        held_base_dir_fd: int | None = None
        try:
            fcntl.flock(dir_fd, fcntl.LOCK_EX)
            fd_st = os.fstat(dir_fd)
            pinned_dir_di = (int(fd_st.st_dev), int(fd_st.st_ino))
            pinned_run_dir = raw_run_dir.resolve()
            lst = os.lstat(pinned_run_dir)
            if (int(lst.st_dev), int(lst.st_ino)) != pinned_dir_di:
                print(
                    f"ERROR: run directory {raw_run_dir} changed concurrently before gate evaluation",
                    file=sys.stderr,
                )
                return 1
            try:
                run_rel = pinned_run_dir.relative_to(repo_root)
            except ValueError:
                print(
                    f"ERROR: {pinned_run_dir} must reside inside repository root {repo_root}",
                    file=sys.stderr,
                )
                return 1

            snap: dict[str, object] = {}
            gate_rc = enforce_t0_gates(
                repo_root, [str(pinned_run_dir)], out_verified_snapshot=snap
            )
            raw_bfd = snap.get("base_dir_fd")
            if isinstance(raw_bfd, int):
                held_base_dir_fd = raw_bfd
            if gate_rc != 0:
                return gate_rc
            manifest = snap["manifest"]
            assert isinstance(manifest, dict)
            cand_blobs = snap["cand_blobs"]
            assert isinstance(cand_blobs, dict)
            cand_optional_blobs = snap["cand_optional_blobs"]
            assert isinstance(cand_optional_blobs, dict)
            is_t0 = bool(snap["is_t0"])
            base_dir = snap["base_dir"]
            assert isinstance(base_dir, pathlib.Path)
            base_dir_di = snap["base_dir_di"]
            base_blobs = snap["base_blobs"]
            assert isinstance(base_blobs, dict)
            base_optional_blobs = snap["base_optional_blobs"]
            assert isinstance(base_optional_blobs, dict)
            ledger_snapshot = snap["ledger_snapshot"]
            assert isinstance(ledger_snapshot, dict)
            gates_yaml_snap = snap["gates_yaml"]
            assert isinstance(gates_yaml_snap, pathlib.Path)
            t0_sha_snap = str(snap["t0_sha"])
            trusted_ref_snap = snap.get("trusted_ref")
            assert trusted_ref_snap is None or isinstance(trusted_ref_snap, str)
            trusted_main_ref_snap = snap.get("trusted_main_ref")
            assert trusted_main_ref_snap is None or isinstance(
                trusted_main_ref_snap, str
            )
            has_git_repo = (repo_root / ".git").exists()
            raw_t0_suite_ledger = (
                raw_run_dir.parent / checker.PREMEASUREMENT_LEDGER_FILENAME
            )
            pre_t0_suite_ledger_bytes: bytes | None = None
            if is_t0:
                try:
                    checker.reject_symlinks_along_path(
                        raw_t0_suite_ledger, stop_at=repo_root.parent
                    )
                    if os.path.lexists(raw_t0_suite_ledger):
                        pre_t0_suite_ledger_bytes = (
                            checker._read_regular_bytes_nofollow(
                                raw_t0_suite_ledger.resolve()
                            )
                        )
                except (ValueError, OSError) as exc:
                    print(
                        f"ERROR: invalid pairing ledger in {raw_run_dir.parent}: {exc}",
                        file=sys.stderr,
                    )
                    return 1

            report_path = pinned_run_dir / "report.md"
            try:
                report_bytes = checker._read_regular_bytes_nofollow(report_path)
            except OSError as exc:
                print(
                    f"ERROR: missing or non-regular {report_path}: {exc}",
                    file=sys.stderr,
                )
                return 1

            try:
                d = _set_root_nofollow(repo_root, checker)
                with _nofollow_toolkit_io_guard(repo_root, checker):
                    _suite_file, suite = find_suite(manifest["suite_id"])
                    if suite is None:
                        print(
                            f"ERROR: {manifest['suite_id']!r} has no declaration; nothing to publish against",
                            file=sys.stderr,
                        )
                        return 1
                    if manifest.get("local_commits_allowed"):
                        print(
                            f"ERROR: {pinned_run_dir}/run.yaml was recorded with --allow-local-commits: "
                            "a commit it records may exist only locally, so the run is a probe and is never published",
                            file=sys.stderr,
                        )
                        return 1
                    allocation = (manifest.get("threads") or {}).get("allocation")
                    if allocation and not allocation["ok"]:
                        probs = "\n  ".join(
                            f"{key}T: {p}"
                            for key, row in allocation["rows"].items()
                            for p in row["problems"]
                        )
                        print(
                            f"ERROR: {pinned_run_dir}/run.yaml records a CPU set that is not the one its rows declare "
                            f"(threads.allocation.ok is false); nothing published:\n  {probs}",
                            file=sys.stderr,
                        )
                        return 1

                    listed_csvs = [str(f) for f in (manifest.get("result_files") or [])]
                    with tempfile.TemporaryDirectory(
                        prefix="pbench-pub-verify-"
                    ) as st_tmp:
                        st_dir = pathlib.Path(st_tmp)
                        for fname, fblob in cand_blobs.items():
                            if pathlib.Path(fname).name == fname and fname not in (
                                "",
                                ".",
                                "..",
                            ):
                                (st_dir / fname).write_bytes(fblob)
                        for fname in listed_csvs:
                            if fname not in cand_blobs:
                                print(
                                    f"ERROR: missing gate-verified CSV blob {fname!r} for {pinned_run_dir}",
                                    file=sys.stderr,
                                )
                                return 1
                        val_errors = toolkit_validate_run.validate(
                            st_dir / "run.yaml", check_git=True, allow_pre_release=False
                        )
                        if val_errors:
                            detail = "\n".join(f"  {e}" for e in val_errors)
                            print(
                                f"ERROR: {pinned_run_dir}/run.yaml does not validate; nothing published\n{detail}",
                                file=sys.stderr,
                            )
                            return 1
                        suite_decl = toolkit_report_run.declaration_for(manifest)
                        rows = toolkit_report_run.read_rows(
                            [st_dir / f for f in listed_csvs]
                        )
                        staged_display_dir = _StagedDisplayRunDir(
                            st_dir, run_rel, repo_root
                        )
                        expected_report_txt = toolkit_report_run.render(
                            manifest, suite_decl, rows, staged_display_dir
                        )
            except (
                KeyError,
                ValueError,
                OSError,
                SystemExit,
                UnicodeDecodeError,
                yaml.YAMLError,
            ) as exc:
                print(
                    f"ERROR: failed to validate or render report from gate-verified snapshot for {pinned_run_dir}: {exc}",
                    file=sys.stderr,
                )
                return 1

            expected_report_bytes = expected_report_txt.encode("utf-8")
            if report_bytes != expected_report_bytes:
                print(
                    f"ERROR: {report_path} does not match report rendered from gate-verified CSVs; "
                    "regenerate with scripts/report_run.py before publishing",
                    file=sys.stderr,
                )
                return 1

            raw_result_root = repo_root / "result"
            try:
                checker.reject_symlinks_along_path(
                    raw_result_root, stop_at=repo_root.parent
                )
            except ValueError as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1
            result_root = pathlib.Path(os.path.abspath(str(raw_result_root)))
            dest_page = toolkit_publish_mod.page_path(manifest)
            index_path = d.index_path
            hist_path = toolkit_gen_index.history_path()
            tracked_outputs = (dest_page, index_path, hist_path)
            if ".." in dest_page.parts:
                print(
                    f"ERROR: target output path {dest_page} contains '..' path traversal",
                    file=sys.stderr,
                )
                return 1
            for out_p in tracked_outputs:
                resolved_out = pathlib.Path(os.path.abspath(str(out_p)))
                if (
                    not resolved_out.is_relative_to(result_root)
                    or resolved_out == result_root
                ):
                    print(
                        f"ERROR: target output path {out_p} escapes result root {result_root}",
                        file=sys.stderr,
                    )
                    return 1
            prof_part = str(manifest["target_profile"])
            suite_part = str(manifest["suite_id"])
            expected_cell_dir = result_root / prof_part / suite_part
            dest_abs = pathlib.Path(os.path.abspath(str(dest_page)))
            dest_name = dest_abs.name
            if (
                dest_abs.parent != expected_cell_dir
                or dest_name in ("", ".", "..")
                or "/" in dest_name
                or "\\" in dest_name
            ):
                print(
                    f"ERROR: target output page {dest_page} must reside directly inside {expected_cell_dir}",
                    file=sys.stderr,
                )
                return 1
            dest_rel_posix = dest_abs.relative_to(repo_root).as_posix()

            try:
                dfds, created_dirs = _open_or_create_result_dirs_nofollow(
                    repo_root, checker, (prof_part, suite_part)
                )
            except (ValueError, OSError) as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1

            committed_ok = False
            try:
                result_dfd = dfds[1]
                cell_dfd = dfds[3]
                slot_specs: dict[str, tuple[int, str, pathlib.Path]] = {
                    "dest": (cell_dfd, dest_name, dest_page),
                    "index": (result_dfd, "INDEX.md", index_path),
                    "history": (result_dfd, "HISTORY.md", hist_path),
                }
                prev_states: dict[str, tuple[bytes, tuple[int, int]] | None] = {}
                try:
                    for skey, (sdfd, sbname, _) in slot_specs.items():
                        prev_states[skey] = _read_regular_with_stat_at_dfd(
                            sdfd, sbname
                        )
                except OSError as exc:
                    print(
                        f"ERROR: unreadable or non-regular output file under {result_root}: {exc}",
                        file=sys.stderr,
                    )
                    return 1

                prev_dest_bytes = (
                    None if prev_states["dest"] is None else prev_states["dest"][0]
                )
                expected_hdr = toolkit_publish_mod.page_header(run_rel).encode("utf-8")
                expected_published_bytes = expected_hdr + expected_report_bytes
                covers = coverage_of(suite, manifest) == "full"
                existing_full = (
                    None
                    if covers or prev_dest_bytes is None
                    else _safe_published_full_from_bytes(
                        prev_dest_bytes, suite, repo_root, checker
                    )
                )
                if covers or prev_dest_bytes is None:
                    should_write_dest_page = True
                    expect_existing_indexed = False
                    dest_action_msg = (
                        f"published {dest_page.relative_to(repo_root)} from {run_rel} "
                        f"(coverage={'full' if covers else 'partial'})"
                    )
                elif existing_full is True:
                    should_write_dest_page = False
                    expect_existing_indexed = True
                    dest_action_msg = (
                        f"kept the existing {dest_page.relative_to(repo_root)}: this run is partial "
                        "and the page already there covers the whole declaration"
                    )
                elif existing_full is None:
                    should_write_dest_page = False
                    expect_existing_indexed = False
                    dest_action_msg = (
                        f"kept the existing {dest_page.relative_to(repo_root)}: its provenance cannot "
                        "be read, so this partial run will not overwrite it. Re-publish it from its "
                        "own run, or say in the commit message why it is being replaced."
                    )
                else:
                    should_write_dest_page = True
                    expect_existing_indexed = False
                    dest_action_msg = (
                        f"replaced the partial {dest_page.relative_to(repo_root)} with this run "
                        "(coverage=partial): the page it held did not cover the whole declaration"
                    )

                try:
                    cas_dfd, cas_parent_dfd, cas_dirname, close_cas_parent = (
                        _open_private_cas_dir(result_dfd, repo_root, checker)
                    )
                except (ValueError, OSError) as exc:
                    print(
                        f"ERROR: failed to pre-stage publication outputs under {result_root}: {exc}",
                        file=sys.stderr,
                    )
                    return 1

                bak_staged: dict[str, tuple[str, tuple[int, int]]] = {}
                new_dest_tmp: str | None = None
                new_dest_di: tuple[int, int] | None = None
                idx_new_tmp: str | None = None
                idx_new_fd: int | None = None
                idx_new_di: tuple[int, int] | None = None
                hist_new_tmp: str | None = None
                hist_new_fd: int | None = None
                hist_new_di: tuple[int, int] | None = None
                replaced_slots: list[str] = []
                new_slot_records: dict[str, tuple[tuple[int, int], bytes]] = {}
                try:
                    try:
                        for skey, pstate in prev_states.items():
                            if pstate is not None:
                                _, sbname, _ = slot_specs[skey]
                                bak_staged[skey] = _stage_temp_bytes_at_dfd(
                                    cas_dfd, f"{skey}.{sbname}", pstate[0], "bak"
                                )
                        if should_write_dest_page:
                            new_dest_tmp, new_dest_di = _stage_temp_bytes_at_dfd(
                                cas_dfd,
                                f"dest.{dest_name}",
                                expected_published_bytes,
                                "new",
                            )
                        idx_new_tmp, idx_new_fd = _open_temp_at_dfd(
                            cas_dfd, "INDEX.md", "new"
                        )
                        hist_new_tmp, hist_new_fd = _open_temp_at_dfd(
                            cas_dfd, "HISTORY.md", "new"
                        )
                    except OSError as exc:
                        print(
                            f"ERROR: failed to pre-stage publication outputs under {result_root}: {exc}",
                            file=sys.stderr,
                        )
                        return 1

                    if should_write_dest_page and new_dest_tmp is not None:
                        assert new_dest_di is not None
                        new_slot_records["dest"] = (
                            new_dest_di,
                            expected_published_bytes,
                        )
                        replaced_slots.append("dest")
                        try:
                            _atomic_cas_install_at_dfd(
                                cell_dfd,
                                dest_name,
                                new_dest_tmp,
                                new_dest_di,
                                expected_published_bytes,
                                prev_states["dest"],
                                cas_dfd=cas_dfd,
                            )
                            new_dest_tmp = None
                        except OSError as exc:
                            print(
                                f"ERROR: failed to install {dest_page} atomically ({exc}); aborted",
                                file=sys.stderr,
                            )
                            return 1

                    req_sources = (
                        {dest_rel_posix: pinned_run_dir}
                        if should_write_dest_page
                        else None
                    )
                    req_present = (
                        {dest_rel_posix} if expect_existing_indexed else None
                    )
                    manifest_ovr = {
                        (pinned_run_dir / "run.yaml").resolve(): manifest
                    }
                    if not is_t0 and "run.yaml" in base_blobs:
                        base_m = yaml.safe_load(
                            base_blobs["run.yaml"].decode("utf-8", errors="strict")
                        )
                        if isinstance(base_m, dict):
                            manifest_ovr[(base_dir / "run.yaml").resolve()] = base_m
                    indexed_input_blobs: dict[pathlib.Path, bytes] = {}
                    try:
                        idx_bytes, hist_bytes = render_index_and_history(
                            repo_root,
                            checker,
                            manifest_overrides=manifest_ovr,
                            required_published_sources=req_sources,
                            required_present_pages=req_present,
                            out_indexed_input_blobs=indexed_input_blobs,
                        )
                    except (
                        OSError,
                        ValueError,
                        RuntimeError,
                        SystemExit,
                        UnicodeDecodeError,
                        yaml.YAMLError,
                    ) as exc:
                        print(
                            f"ERROR: failed to render result index ({exc}); rolling back published outputs",
                            file=sys.stderr,
                        )
                        return 1

                    try:
                        assert idx_new_fd is not None and idx_new_tmp is not None
                        fd_i = idx_new_fd
                        idx_new_fd = None
                        idx_new_di = _write_and_close_temp_fd(
                            fd_i, idx_new_tmp, idx_bytes
                        )

                        assert hist_new_fd is not None and hist_new_tmp is not None
                        fd_h = hist_new_fd
                        hist_new_fd = None
                        hist_new_di = _write_and_close_temp_fd(
                            fd_h, hist_new_tmp, hist_bytes
                        )

                        new_slot_records["index"] = (idx_new_di, idx_bytes)
                        replaced_slots.append("index")
                        _atomic_cas_install_at_dfd(
                            result_dfd,
                            "INDEX.md",
                            idx_new_tmp,
                            idx_new_di,
                            idx_bytes,
                            prev_states["index"],
                            cas_dfd=cas_dfd,
                        )
                        idx_new_tmp = None

                        new_slot_records["history"] = (hist_new_di, hist_bytes)
                        replaced_slots.append("history")
                        _atomic_cas_install_at_dfd(
                            result_dfd,
                            "HISTORY.md",
                            hist_new_tmp,
                            hist_new_di,
                            hist_bytes,
                            prev_states["history"],
                            cas_dfd=cas_dfd,
                        )
                        hist_new_tmp = None
                    except OSError as exc:
                        print(
                            f"ERROR: failed to write result index ({exc}); rolling back published outputs",
                            file=sys.stderr,
                        )
                        return 1

                    try:
                        checker.reject_symlinks_along_path(
                            raw_result_root, stop_at=repo_root.parent
                        )
                        checker.reject_symlinks_in_subtree(
                            raw_result_root, stop_at=repo_root.parent
                        )
                        res_lst = os.lstat(raw_result_root)
                        res_fd_st = os.fstat(result_dfd)
                        cell_lst = os.lstat(expected_cell_dir)
                        cell_fd_st = os.fstat(cell_dfd)
                        if (
                            int(res_lst.st_dev),
                            int(res_lst.st_ino),
                        ) != (
                            int(res_fd_st.st_dev),
                            int(res_fd_st.st_ino),
                        ) or (
                            int(cell_lst.st_dev),
                            int(cell_lst.st_ino),
                        ) != (
                            int(cell_fd_st.st_dev),
                            int(cell_fd_st.st_ino),
                        ):
                            raise ValueError(
                                f"result directory tree under {raw_result_root} was replaced concurrently"
                            )
                        got_page_bytes = _read_regular_at_dfd(cell_dfd, dest_name)
                        got_idx_bytes = _read_regular_at_dfd(result_dfd, "INDEX.md")
                        got_hist_bytes = _read_regular_at_dfd(result_dfd, "HISTORY.md")
                        got_all_inputs, *_ = _snapshot_index_inputs_nofollow(
                            repo_root, checker
                        )
                    except (ValueError, OSError) as exc:
                        print(
                            f"ERROR: published output missing or non-regular after publication ({exc}); rolled back",
                            file=sys.stderr,
                        )
                        return 1
                    want_dest_bytes = (
                        expected_published_bytes
                        if should_write_dest_page
                        else prev_dest_bytes
                    )
                    if (
                        got_page_bytes != want_dest_bytes
                        or got_idx_bytes != idx_bytes
                        or got_hist_bytes != hist_bytes
                        or got_all_inputs != indexed_input_blobs
                    ):
                        print(
                            f"ERROR: published output diverged from gate-verified snapshot; rolled back",
                            file=sys.stderr,
                        )
                        return 1

                    # Final pre-commit check: verify candidate run, paired T0 baseline, and
                    # suite-level premeasurement-pairings.jsonl immediately before committing.
                    try:
                        checker.reject_symlinks_along_path(raw_run_dir)
                        checker.reject_symlinks_in_subtree(pinned_run_dir)
                        post_lst = os.lstat(pinned_run_dir)
                        post_rep = checker._read_regular_bytes_nofollow(report_path)
                        blobs_intact = all(
                            checker._read_regular_bytes_nofollow(
                                pinned_run_dir / rel_name
                            )
                            == exp_blob
                            for rel_name, exp_blob in cand_blobs.items()
                        )
                        opts_intact = True
                        for opt_name, exp_opt in cand_optional_blobs.items():
                            opt_path = pinned_run_dir / opt_name
                            if exp_opt is None:
                                if os.path.lexists(opt_path):
                                    opts_intact = False
                                    break
                            else:
                                if (
                                    checker._read_regular_bytes_nofollow(opt_path)
                                    != exp_opt
                                ):
                                    opts_intact = False
                                    break
                        base_intact = True
                        ledger_intact = True

                        def _verify_newly_completed_ledger_runs(
                            l_file: pathlib.Path,
                            pre_b: bytes,
                            post_b: bytes,
                            l_t0_sha: str | None,
                            l_has_git: bool,
                        ) -> None:
                            checker.reject_symlinks_along_path(
                                gates_yaml_snap, stop_at=repo_root.parent
                            )
                            active_comp = (
                                checker.validate_pairing_ledger_state_machine(
                                    l_file,
                                    post_b,
                                    t0_sha=l_t0_sha,
                                    has_git=l_has_git,
                                    check_disqualified_dirs_absent=True,
                                    verify_active_completed_runs_on_disk=True,
                                )
                            )
                            pre_comp = (
                                checker.validate_pairing_ledger_state_machine(
                                    l_file,
                                    pre_b,
                                    t0_sha=l_t0_sha,
                                    has_git=l_has_git,
                                    check_disqualified_dirs_absent=False,
                                    verify_active_completed_runs_on_disk=False,
                                )
                                if pre_b
                                else {}
                            )
                            for iid, (_, comp_row, _) in sorted(
                                active_comp.items()
                            ):
                                if iid in pre_comp:
                                    continue
                                crun_name = str(comp_row["candidate_run"])
                                other_crun_dir = (l_file.parent / crun_name).resolve()
                                if other_crun_dir == pinned_run_dir:
                                    continue
                                other_t0_dir = (
                                    l_file.parent / str(comp_row["t0_run"])
                                ).resolve()
                                other_waivers = checker.load_waiver_patterns(
                                    other_crun_dir
                                )
                                other_rc, other_lines = checker.evaluate(
                                    gates_yaml_snap,
                                    other_t0_dir,
                                    other_crun_dir,
                                    other_t0_dir / "gates.json",
                                    other_crun_dir / "gates.json",
                                    allow_newly_skipped=other_waivers,
                                    repo_root=repo_root,
                                    trusted_gates_ref=trusted_ref_snap,
                                    trusted_main_ref=trusted_main_ref_snap,
                                )
                                if other_rc != 0:
                                    raise ValueError(
                                        f"concurrently appended completed run {crun_name!r} failed T0 gate check: "
                                        + "; ".join(other_lines[:3])
                                    )

                        verified_ledger_raw_path: pathlib.Path | None = None
                        verified_ledger_resolved_path: pathlib.Path | None = None
                        verified_ledger_bytes: bytes | None = None

                        if is_t0:
                            verified_ledger_raw_path = raw_t0_suite_ledger
                            checker.reject_symlinks_along_path(
                                raw_t0_suite_ledger, stop_at=repo_root.parent
                            )
                            if os.path.lexists(raw_t0_suite_ledger):
                                t0_lpath = raw_t0_suite_ledger.resolve()
                                verified_ledger_resolved_path = t0_lpath
                                post_t0_lbytes = checker._read_regular_bytes_nofollow(
                                    t0_lpath
                                )
                                verified_ledger_bytes = post_t0_lbytes
                                pre_b_eff = pre_t0_suite_ledger_bytes or b""
                                if not post_t0_lbytes.startswith(pre_b_eff):
                                    ledger_intact = False
                                elif len(post_t0_lbytes) > len(pre_b_eff):
                                    _verify_newly_completed_ledger_runs(
                                        t0_lpath,
                                        pre_b_eff,
                                        post_t0_lbytes,
                                        t0_sha_snap,
                                        has_git_repo,
                                    )
                            elif pre_t0_suite_ledger_bytes is not None:
                                ledger_intact = False
                        if not is_t0:
                            checker.reject_symlinks_along_path(base_dir)
                            checker.reject_symlinks_in_subtree(base_dir)
                            post_blst = os.lstat(base_dir)
                            if (
                                int(post_blst.st_dev),
                                int(post_blst.st_ino),
                            ) != base_dir_di:
                                base_intact = False
                            elif not all(
                                checker._read_regular_bytes_nofollow(
                                    base_dir / brel
                                )
                                == bexp
                                for brel, bexp in base_blobs.items()
                            ):
                                base_intact = False
                            else:
                                for bopt_name, bopt_exp in base_optional_blobs.items():
                                    bopt_path = base_dir / bopt_name
                                    if bopt_exp is None:
                                        if os.path.lexists(bopt_path):
                                            base_intact = False
                                            break
                                    elif (
                                        checker._read_regular_bytes_nofollow(bopt_path)
                                        != bopt_exp
                                    ):
                                        base_intact = False
                                        break
                            raw_lpath = ledger_snapshot.get("raw_ledger_path")
                            lpath = ledger_snapshot.get("ledger_path")
                            pre_lbytes = ledger_snapshot.get("ledger_bytes")
                            if (
                                not isinstance(raw_lpath, pathlib.Path)
                                or not isinstance(lpath, pathlib.Path)
                                or not isinstance(pre_lbytes, bytes)
                            ):
                                ledger_intact = False
                            else:
                                verified_ledger_raw_path = raw_lpath
                                verified_ledger_resolved_path = lpath
                                checker.reject_symlinks_along_path(raw_lpath)
                                post_lbytes = checker._read_regular_bytes_nofollow(
                                    lpath
                                )
                                verified_ledger_bytes = post_lbytes
                                if not post_lbytes.startswith(pre_lbytes):
                                    ledger_intact = False
                                elif len(post_lbytes) > len(pre_lbytes):
                                    _verify_newly_completed_ledger_runs(
                                        lpath,
                                        pre_lbytes,
                                        post_lbytes,
                                        ledger_snapshot.get("t0_sha"),
                                        bool(ledger_snapshot.get("has_git")),
                                    )
                                    checker.verify_premeasurement_pairing_witnesses(
                                        pinned_run_dir,
                                        manifest,
                                        str(ledger_snapshot["pin_name"]),
                                        str(ledger_snapshot["expected_ev_sha"]),
                                        launcher_bytes_override=ledger_snapshot.get(
                                            "launcher_bytes"
                                        ),
                                        binfo_text_override=ledger_snapshot.get(
                                            "binfo_text"
                                        ),
                                        t0_completed_timestamp=ledger_snapshot.get(
                                            "t0_completed_timestamp"
                                        ),
                                        pin_reg_commit=ledger_snapshot.get(
                                            "pin_reg_commit"
                                        ),
                                        reg_commit_timestamp=ledger_snapshot.get(
                                            "reg_commit_timestamp"
                                        ),
                                        ledger_bytes_override=post_lbytes,
                                        t0_sha=ledger_snapshot.get("t0_sha"),
                                        has_git=bool(ledger_snapshot.get("has_git")),
                                    )
                    except (ValueError, OSError) as exc:
                        print(
                            f"ERROR: run, paired T0 baseline, or pairing ledger mutated during publication ({exc}); rolled back",
                            file=sys.stderr,
                        )
                        return 1
                    if (
                        (int(post_lst.st_dev), int(post_lst.st_ino)) != pinned_dir_di
                        or not blobs_intact
                        or not opts_intact
                        or not base_intact
                        or not ledger_intact
                        or post_rep != expected_report_bytes
                    ):
                        print(
                            f"ERROR: {pinned_run_dir}, paired T0 baseline, or pairing ledger changed concurrently during publication; rolled back",
                            file=sys.stderr,
                        )
                        return 1

                    # Re-confirm published outputs, all index inputs, and the suite pairing ledger
                    # immediately before commit (with zero intervening print/blocking I/O).
                    try:
                        res_lst2 = os.lstat(raw_result_root)
                        res_fd_st2 = os.fstat(result_dfd)
                        cell_lst2 = os.lstat(expected_cell_dir)
                        cell_fd_st2 = os.fstat(cell_dfd)
                        if (
                            int(res_lst2.st_dev),
                            int(res_lst2.st_ino),
                        ) != (
                            int(res_fd_st2.st_dev),
                            int(res_fd_st2.st_ino),
                        ) or (
                            int(cell_lst2.st_dev),
                            int(cell_lst2.st_ino),
                        ) != (
                            int(cell_fd_st2.st_dev),
                            int(cell_fd_st2.st_ino),
                        ):
                            raise ValueError(
                                f"result directory tree under {raw_result_root} was replaced concurrently"
                            )
                        got_page_bytes2 = _read_regular_at_dfd(cell_dfd, dest_name)
                        got_idx_bytes2 = _read_regular_at_dfd(result_dfd, "INDEX.md")
                        got_hist_bytes2 = _read_regular_at_dfd(result_dfd, "HISTORY.md")
                        got_all_inputs2, *_ = _snapshot_index_inputs_nofollow(
                            repo_root, checker
                        )
                        final_ledger_ok = True
                        if verified_ledger_raw_path is not None:
                            checker.reject_symlinks_along_path(
                                verified_ledger_raw_path, stop_at=repo_root.parent
                            )
                            if verified_ledger_bytes is None:
                                if os.path.lexists(verified_ledger_raw_path):
                                    final_ledger_ok = False
                            else:
                                assert verified_ledger_resolved_path is not None
                                if (
                                    checker._read_regular_bytes_nofollow(
                                        verified_ledger_resolved_path
                                    )
                                    != verified_ledger_bytes
                                ):
                                    final_ledger_ok = False
                    except (ValueError, OSError) as exc:
                        print(
                            f"ERROR: published output or pairing ledger mutated during pre-commit check ({exc}); rolled back",
                            file=sys.stderr,
                        )
                        return 1
                    if (
                        got_page_bytes2 != want_dest_bytes
                        or got_idx_bytes2 != idx_bytes
                        or got_hist_bytes2 != hist_bytes
                        or got_all_inputs2 != indexed_input_blobs
                        or not final_ledger_ok
                    ):
                        print(
                            f"ERROR: published output, index inputs, or pairing ledger diverged before commit; rolled back",
                            file=sys.stderr,
                        )
                        return 1

                    committed_ok = True
                    print(dest_action_msg)
                    print(f"wrote {index_path.relative_to(repo_root)}")
                    print(f"wrote {hist_path.relative_to(repo_root)}")
                    return 0
                finally:
                    for open_fd in (idx_new_fd, hist_new_fd):
                        if open_fd is not None:
                            try:
                                os.close(open_fd)
                            except OSError:
                                pass
                    if committed_ok:
                        for skey, (b_tmp, b_di) in list(bak_staged.items()):
                            sdfd, sbname, _ = slot_specs[skey]
                            pstate = prev_states[skey]
                            if pstate is not None:
                                _cleanup_temp_or_preserve_foreign_at_dfd(
                                    cas_dfd,
                                    b_tmp,
                                    sbname,
                                    {(pstate[0], b_di)},
                                    target_dfd=sdfd,
                                )
                    else:
                        for skey in reversed(replaced_slots):
                            sdfd, sbname, _ = slot_specs[skey]
                            exp_di, exp_b = new_slot_records[skey]
                            _atomic_cas_rollback_at_dfd(
                                sdfd,
                                sbname,
                                exp_di,
                                exp_b,
                                prev_states[skey],
                                bak_staged.pop(skey, None),
                                cas_dfd=cas_dfd,
                            )
                        for skey, (b_tmp, b_di) in list(bak_staged.items()):
                            sdfd, sbname, _ = slot_specs[skey]
                            pstate = prev_states[skey]
                            if pstate is not None:
                                _cleanup_temp_or_preserve_foreign_at_dfd(
                                    cas_dfd,
                                    b_tmp,
                                    sbname,
                                    {(pstate[0], b_di)},
                                    target_dfd=sdfd,
                                )
                    if new_dest_tmp is not None and new_dest_di is not None:
                        owned_dest_tmp = {(expected_published_bytes, new_dest_di)}
                        if prev_states["dest"] is not None:
                            owned_dest_tmp.add(prev_states["dest"])
                        _cleanup_temp_or_preserve_foreign_at_dfd(
                            cas_dfd,
                            new_dest_tmp,
                            dest_name,
                            owned_dest_tmp,
                            target_dfd=cell_dfd,
                        )
                    for unconsumed_idx_tmp, unconsumed_di, ubname, upayload, uskey in (
                        (
                            idx_new_tmp,
                            idx_new_di,
                            "INDEX.md",
                            idx_bytes if "idx_bytes" in locals() else b"",
                            "index",
                        ),
                        (
                            hist_new_tmp,
                            hist_new_di,
                            "HISTORY.md",
                            hist_bytes if "hist_bytes" in locals() else b"",
                            "history",
                        ),
                    ):
                        if unconsumed_idx_tmp is not None:
                            if unconsumed_di is not None:
                                owned_u = {(upayload, unconsumed_di)}
                                if prev_states[uskey] is not None:
                                    owned_u.add(prev_states[uskey])
                                _cleanup_temp_or_preserve_foreign_at_dfd(
                                    cas_dfd,
                                    unconsumed_idx_tmp,
                                    ubname,
                                    owned_u,
                                    target_dfd=result_dfd,
                                )
                            else:
                                try:
                                    os.unlink(unconsumed_idx_tmp, dir_fd=cas_dfd)
                                except OSError:
                                    pass
                    _close_private_cas_dir(
                        cas_dfd, cas_parent_dfd, cas_dirname, close_cas_parent
                    )
            finally:
                _close_result_dfds_with_optional_prune(
                    dfds, created_dirs, prune_created=not committed_ok
                )
        finally:
            if held_base_dir_fd is not None:
                try:
                    fcntl.flock(held_base_dir_fd, fcntl.LOCK_UN)
                finally:
                    os.close(held_base_dir_fd)
            try:
                fcntl.flock(dir_fd, fcntl.LOCK_UN)
            finally:
                os.close(dir_fd)
    finally:
        try:
            fcntl.flock(pub_lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(pub_lock_fd)


if __name__ == "__main__":
    sys.exit(main())
