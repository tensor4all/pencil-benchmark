#!/usr/bin/env python3
"""Gate-enforcing wrapper around `campaign_toolkit.record_run`.

Persists an independent suite-level pre-measurement pairing record (`premeasurement-pairings.jsonl`)
and stamps the paired `T0` run + evidence bundle SHA-256 into `pbench-launch` (`binary.sha256` and
`binary-info.txt`) before measuring any non-`T0` candidate, verifies non-empty per-CPU `cpufreq`
policies across all measured CPUs before and after timing, removes rejected timing runs on drift,
and always passes `--no-publish` to `campaign_toolkit.record_run` so raw runs never bypass `T0` gates.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import datetime
import errno
import fcntl
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import signal
import stat
import subprocess
import sys
import tempfile
import urllib.parse
import uuid

import yaml
from campaign_toolkit import descriptor as toolkit_descriptor
from campaign_toolkit.record_run import main as toolkit_record_main
from campaign_toolkit.stack import rev_file_value

PREMEASUREMENT_LEDGER_FILENAME = "premeasurement-pairings.jsonl"


class AmbiguousLedgerAppendError(OSError):
    """Raised when a ledger row may already be visible/committed on disk, so callers
    must preserve on-disk run evidence rather than treating the append as uncommitted."""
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


def _try_leased_match_and_unlink_at_dfd(
    dfd: int,
    tmp_name: str,
    owned_states: set[tuple[bytes, tuple[int, int]]],
) -> bool:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        rfd = os.open(tmp_name, flags, dir_fd=dfd)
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
        try:
            os.close(rfd)
        except OSError:
            pass


def load_script_module(root: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, root / "scripts" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def existing_run_dirs(root: pathlib.Path) -> set[pathlib.Path]:
    data_dir = root / "data" / "results"
    if not data_dir.is_dir():
        return set()
    return {p.parent.resolve() for p in data_dir.rglob("run.yaml")}


def list_online_cpu_ids(fs_root: pathlib.Path = pathlib.Path("/")) -> list[int]:
    cpu_base = fs_root / "sys/devices/system/cpu"
    try:
        return sorted(int(p.name[3:]) for p in cpu_base.glob("cpu[0-9]*") if p.name[3:].isdigit())
    except OSError:
        return []


def open_nofollow_dir_under_root(
    root: pathlib.Path,
    target_dir: pathlib.Path,
    *,
    create_dirs: bool = False,
    expected_dev_ino: tuple[int, int] | None = None,
) -> int:
    if os.path.islink(root):
        raise OSError(errno.ELOOP, f"symbolic link is forbidden at root: {root}")
    rel_parts = target_dir.relative_to(root).parts
    if any(p in ("", ".", "..") for p in rel_parts):
        raise OSError(errno.EINVAL, f"invalid relative path {rel_parts!r} under {root}")
    dfd = os.open(str(root), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for dname in rel_parts:
            try:
                next_dfd = os.open(
                    dname, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dfd
                )
            except FileNotFoundError:
                if not create_dirs:
                    raise
                try:
                    os.mkdir(dname, 0o755, dir_fd=dfd)
                except FileExistsError:
                    pass
                next_dfd = os.open(
                    dname, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dfd
                )
            os.close(dfd)
            dfd = next_dfd
        if expected_dev_ino is not None:
            dst = os.fstat(dfd)
            if (int(dst.st_dev), int(dst.st_ino)) != expected_dev_ino:
                raise OSError(
                    errno.ELOOP,
                    f"directory inode changed for {target_dir}",
                )
        return dfd
    except BaseException:
        os.close(dfd)
        raise


def _empty_and_close_dir_fd(dfd: int) -> None:
    try:
        scan_fd = os.dup(dfd)
        try:
            with os.scandir(scan_fd) as it:
                names = [entry.name for entry in it]
        finally:
            os.close(scan_fd)
        for name in names:
            est = os.stat(name, dir_fd=dfd, follow_symlinks=False)
            if stat.S_ISDIR(est.st_mode):
                exp_sub_di = (int(est.st_dev), int(est.st_ino))
                sub_dfd = os.open(
                    name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dfd
                )
                sub_st = os.fstat(sub_dfd)
                if (int(sub_st.st_dev), int(sub_st.st_ino)) != exp_sub_di:
                    os.close(sub_dfd)
                    raise OSError(
                        errno.ELOOP, f"concurrent subdirectory swap on {name}"
                    )
                _empty_and_close_dir_fd(sub_dfd)
                post_sub_st = os.stat(name, dir_fd=dfd, follow_symlinks=False)
                if not stat.S_ISDIR(post_sub_st.st_mode) or (
                    int(post_sub_st.st_dev),
                    int(post_sub_st.st_ino),
                ) != exp_sub_di:
                    raise OSError(
                        errno.ELOOP,
                        f"concurrent subdirectory swap before rmdir on {name}",
                    )
                os.rmdir(name, dir_fd=dfd)
            else:
                os.unlink(name, dir_fd=dfd)
    finally:
        os.close(dfd)


def rmtree_nofollow_under_root(
    root: pathlib.Path,
    target_dir: pathlib.Path,
    *,
    expected_dev_ino: tuple[int, int] | None = None,
) -> bool:
    try:
        rel_parts = target_dir.relative_to(root).parts
    except ValueError:
        return False
    if not rel_parts or any(p in ("", ".", "..") for p in rel_parts):
        return False
    try:
        parent_dfd = open_nofollow_dir_under_root(root, target_dir.parent)
    except OSError:
        return False
    leaf = rel_parts[-1]
    try:
        try:
            st = os.stat(leaf, dir_fd=parent_dfd, follow_symlinks=False)
        except FileNotFoundError:
            return True
        if not stat.S_ISDIR(st.st_mode):
            return False
        got_di = (int(st.st_dev), int(st.st_ino))
        if expected_dev_ino is not None and got_di != expected_dev_ino:
            return False
        leaf_dfd = os.open(
            leaf, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_dfd
        )
        leaf_st = os.fstat(leaf_dfd)
        if (int(leaf_st.st_dev), int(leaf_st.st_ino)) != got_di:
            os.close(leaf_dfd)
            return False
        _empty_and_close_dir_fd(leaf_dfd)
        post_st = os.stat(leaf, dir_fd=parent_dfd, follow_symlinks=False)
        if not stat.S_ISDIR(post_st.st_mode) or (
            int(post_st.st_dev),
            int(post_st.st_ino),
        ) != got_di:
            return False
        os.rmdir(leaf, dir_fd=parent_dfd)
        os.fsync(parent_dfd)
        return True
    except OSError:
        return False
    finally:
        os.close(parent_dfd)


def _quarantine_pair_digest(suite_rel: str, crun: str, iid: str) -> str:
    return hashlib.sha256(
        f"{suite_rel}\0{crun}\0{iid}".encode("utf-8")
    ).hexdigest()


def _quarantine_suite_tag(suite_rel: str) -> str:
    return hashlib.sha256(suite_rel.encode("utf-8")).hexdigest()[:16]


@contextlib.contextmanager
def _open_leased_confirmed_disqualifications(
    root: pathlib.Path, suite_dir: pathlib.Path
):
    s_dfd = open_nofollow_dir_under_root(root, suite_dir)
    lfd: int | None = None
    leased = False
    try:
        s_st = os.fstat(s_dfd)
        s_di = (int(s_st.st_dev), int(s_st.st_ino))
        rflags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        lfd = os.open(PREMEASUREMENT_LEDGER_FILENAME, rflags, dir_fd=s_dfd)
        lst = os.fstat(lfd)
        if not stat.S_ISREG(lst.st_mode):
            raise OSError(
                errno.EINVAL,
                f"{suite_dir / PREMEASUREMENT_LEDGER_FILENAME} is not a regular file",
            )
        l_di = (int(lst.st_dev), int(lst.st_ino))
        fcntl.fcntl(lfd, _F_SETSIG, signal.SIGURG)
        fcntl.fcntl(lfd, _F_SETLEASE, fcntl.F_RDLCK)
        leased = True
        chunks: list[bytes] = []
        while True:
            buf = os.read(lfd, 65536)
            if not buf:
                break
            chunks.append(buf)
        os.fsync(lfd)
        os.fsync(s_dfd)

        def verify_still_current() -> None:
            cur_s_dfd = open_nofollow_dir_under_root(root, suite_dir)
            try:
                cur_sst = os.fstat(cur_s_dfd)
                if (int(cur_sst.st_dev), int(cur_sst.st_ino)) != s_di:
                    raise OSError(
                        errno.EAGAIN,
                        f"{suite_dir} was moved or replaced concurrently during quarantine cleanup",
                    )
                dent_st = os.stat(
                    PREMEASUREMENT_LEDGER_FILENAME,
                    dir_fd=cur_s_dfd,
                    follow_symlinks=False,
                )
                if (int(dent_st.st_dev), int(dent_st.st_ino)) != l_di:
                    raise OSError(
                        errno.EAGAIN,
                        f"{suite_dir / PREMEASUREMENT_LEDGER_FILENAME} was replaced concurrently during quarantine cleanup",
                    )
            finally:
                try:
                    os.close(cur_s_dfd)
                except OSError:
                    pass

        verify_still_current()
        raw_txt = b"".join(chunks).decode("utf-8", errors="strict")
        confirmed: set[tuple[str, str]] = set()
        for line in raw_txt.splitlines():
            sline = line.strip()
            if not sline:
                continue
            obj = json.loads(sline)
            if (
                isinstance(obj, dict)
                and obj.get("phase") == "disqualified"
                and isinstance(obj.get("candidate_run"), str)
                and obj["candidate_run"]
                and isinstance(obj.get("intent_id"), str)
                and obj["intent_id"]
            ):
                confirmed.add((obj["candidate_run"], obj["intent_id"]))
        yield confirmed, verify_still_current
    finally:
        if leased and lfd is not None:
            try:
                fcntl.fcntl(lfd, _F_SETLEASE, fcntl.F_UNLCK)
            except OSError:
                pass
        if lfd is not None:
            try:
                os.close(lfd)
            except OSError:
                pass
        try:
            os.close(s_dfd)
        except OSError:
            pass


def _hardlink_clone_dir_between_dfds(
    src_parent_dfd: int,
    src_name: str,
    dst_parent_dfd: int,
    dst_name: str,
    *,
    expected_src_di: tuple[int, int] | None = None,
    max_depth: int = 32,
) -> tuple[int, int]:
    if max_depth < 0:
        raise OSError(
            errno.ELOOP, f"quarantine directory nesting too deep at {src_name}"
        )
    src_dfd = os.open(
        src_name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=src_parent_dfd
    )
    dst_dfd: int | None = None
    try:
        src_st = os.fstat(src_dfd)
        if expected_src_di is not None and (
            int(src_st.st_dev),
            int(src_st.st_ino),
        ) != expected_src_di:
            raise OSError(errno.EAGAIN, f"quarantine inode mismatch on {src_name}")
        os.mkdir(dst_name, 0o700, dir_fd=dst_parent_dfd)
        dst_dfd = os.open(
            dst_name,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
            dir_fd=dst_parent_dfd,
        )
        dst_st = os.fstat(dst_dfd)
        for child in sorted(os.listdir(src_dfd)):
            if child in ("", ".", ".."):
                continue
            cst = os.stat(child, dir_fd=src_dfd, follow_symlinks=False)
            if stat.S_ISLNK(cst.st_mode):
                raise OSError(
                    errno.ELOOP, f"symbolic link inside quarantine entry {src_name}/{child}"
                )
            if stat.S_ISDIR(cst.st_mode):
                _hardlink_clone_dir_between_dfds(
                    src_dfd,
                    child,
                    dst_dfd,
                    child,
                    expected_src_di=(int(cst.st_dev), int(cst.st_ino)),
                    max_depth=max_depth - 1,
                )
                continue
            if not stat.S_ISREG(cst.st_mode):
                raise OSError(
                    errno.EINVAL, f"non-regular file in quarantine entry {src_name}/{child}"
                )
            os.link(
                child,
                child,
                src_dir_fd=src_dfd,
                dst_dir_fd=dst_dfd,
                follow_symlinks=False,
            )
        return int(dst_st.st_dev), int(dst_st.st_ino)
    finally:
        if dst_dfd is not None:
            try:
                os.close(dst_dfd)
            except OSError:
                pass
        try:
            os.close(src_dfd)
        except OSError:
            pass


def _hardlink_clone_dir_at_dfd(
    parent_dfd: int,
    src_name: str,
    dst_name: str,
    *,
    expected_src_di: tuple[int, int] | None = None,
) -> tuple[int, int]:
    return _hardlink_clone_dir_between_dfds(
        parent_dfd,
        src_name,
        parent_dfd,
        dst_name,
        expected_src_di=expected_src_di,
    )


def _decode_quarantine_entry_name(
    nm: str,
) -> tuple[str, str, tuple[int, int]] | None:
    parts = nm.split("_", 5)
    if len(parts) != 6 or parts[0] != "q4":
        return None
    if not (
        re.fullmatch(r"[0-9a-f]{64}", parts[1])
        and re.fullmatch(r"[0-9a-f]{16}", parts[2])
        and parts[3].isdigit()
        and parts[4].isdigit()
    ):
        return None
    return parts[1], parts[2], (int(parts[3]), int(parts[4]))


def _decode_rollback_entry_name(
    nm: str,
) -> tuple[str, str, tuple[int, int]] | None:
    parts = nm.split("_", 5)
    if len(parts) != 6 or parts[0] != ".rb4":
        return None
    if not (
        re.fullmatch(r"[0-9a-f]{64}", parts[1])
        and re.fullmatch(r"[0-9a-f]{16}", parts[2])
        and parts[3].isdigit()
        and parts[4].isdigit()
    ):
        return None
    return parts[1], parts[2], (int(parts[3]), int(parts[4]))


def _has_quarantine_entries_for_pair(
    root: pathlib.Path, scope_dir: pathlib.Path, pair: tuple[str, str]
) -> bool:
    q_root = root / "target" / ".disqualify_quarantine"
    if not os.path.lexists(q_root) or os.path.islink(q_root):
        return False
    try:
        s_parts = scope_dir.relative_to(root).parts
    except ValueError:
        return False
    if not s_parts or any(p in ("", ".", "..") for p in s_parts):
        return False
    suite_rel = "/".join(s_parts)
    stag = _quarantine_suite_tag(suite_rel)
    phash = _quarantine_pair_digest(suite_rel, pair[0], pair[1])
    try:
        q_dfd = open_nofollow_dir_under_root(root, q_root)
    except OSError:
        return False
    try:
        for nm in os.listdir(q_dfd):
            parsed = _decode_quarantine_entry_name(nm) or _decode_rollback_entry_name(
                nm
            )
            if parsed is not None and parsed[0] == phash and parsed[1] == stag:
                return True
        return False
    finally:
        os.close(q_dfd)


def sweep_disqualify_quarantine_under_root(
    root: pathlib.Path,
    *,
    scope_dir: pathlib.Path | None = None,
    confirmed_only: bool | None = None,
    require_confirmed_pair: tuple[str, str] | None = None,
    already_holding_publish_lock: bool = False,
) -> bool:
    q_root = root / "target" / ".disqualify_quarantine"
    eff_confirmed = (scope_dir is not None) if confirmed_only is None else confirmed_only
    suite_rel: str | None = None
    suite_tag: str | None = None
    if scope_dir is not None:
        try:
            s_parts = scope_dir.relative_to(root).parts
        except ValueError:
            return False
        if not s_parts or any(p in ("", ".", "..") for p in s_parts):
            return False
        suite_rel = "/".join(s_parts)
        suite_tag = _quarantine_suite_tag(suite_rel)

    def _run_sweep(
        confirmed_hashes: set[str], verify_fn
    ) -> bool:
        if not os.path.lexists(q_root):
            if verify_fn is not None:
                verify_fn()
            return True
        if os.path.islink(q_root):
            return False
        q_dfd = open_nofollow_dir_under_root(root, q_root)
        try:
            names = sorted(os.listdir(q_dfd))
        finally:
            os.close(q_dfd)
        all_removed_ok = True
        staged_rollbacks: list[tuple[str, str, str, tuple[int, int]]] = []
        leftover_confirmed_rbs: list[tuple[str, tuple[int, int]]] = []
        if eff_confirmed:
            q_dfd_op = open_nofollow_dir_under_root(root, q_root)
            try:
                try:
                    for nm in names:
                        if nm in ("", ".", "..") or nm.startswith(
                            "unverified_preserved."
                        ):
                            continue
                        if nm.startswith(".rb"):
                            parsed_rb = _decode_rollback_entry_name(nm)
                            if parsed_rb is not None:
                                rb_ph, rb_stag, rb_di_prev = parsed_rb
                                if (
                                    suite_tag is None or rb_stag == suite_tag
                                ) and rb_ph in confirmed_hashes:
                                    leftover_confirmed_rbs.append((nm, rb_di_prev))
                            continue
                        parsed = _decode_quarantine_entry_name(nm)
                        if parsed is None:
                            continue
                        q_pair_hash, q_stag, q_di = parsed
                        if suite_tag is not None and q_stag != suite_tag:
                            continue
                        if q_pair_hash not in confirmed_hashes:
                            continue
                        if verify_fn is not None:
                            verify_fn()
                        rb_tmp_name = f".rb_tmp_{os.getpid()}.{uuid.uuid4().hex[:16]}"
                        rb_name = ""
                        try:
                            rb_di = _hardlink_clone_dir_at_dfd(
                                q_dfd_op, nm, rb_tmp_name, expected_src_di=q_di
                            )
                            rb_name = (
                                f".rb4_{q_pair_hash}_{q_stag}_{rb_di[0]}_{rb_di[1]}"
                                f"_{os.getpid()}.{uuid.uuid4().hex[:16]}"
                            )
                            _renameat2_dfd(
                                q_dfd_op,
                                rb_tmp_name,
                                q_dfd_op,
                                rb_name,
                                _RENAME_NOREPLACE,
                            )
                        except OSError as exc:
                            rmtree_nofollow_under_root(root, q_root / rb_tmp_name)
                            if rb_name:
                                rmtree_nofollow_under_root(root, q_root / rb_name)
                            raise OSError(
                                errno.EAGAIN,
                                f"failed to stage rollback mirror for {nm}: {exc}",
                            ) from exc
                        staged_rollbacks.append(
                            (rb_name, q_pair_hash, q_stag, rb_di)
                        )
                        if not rmtree_nofollow_under_root(
                            root, q_root / nm, expected_dev_ino=q_di
                        ):
                            raise OSError(
                                errno.EAGAIN,
                                f"failed to remove quarantine entry {nm}",
                            )
                    # Single final verification AFTER all q4_* removals and BEFORE any .rb4_* mirror
                    # is deleted: if this fails, EVERY removed q4_* is restored from staged_rollbacks!
                    if verify_fn is not None:
                        verify_fn()
                except BaseException:
                    for rb_nm, q_ph, q_st, rb_d_i in staged_rollbacks:
                        restored_nm = (
                            f"q4_{q_ph}_{q_st}_{rb_d_i[0]}_{rb_d_i[1]}"
                            f"_{os.getpid()}.{uuid.uuid4().hex[:16]}"
                        )
                        try:
                            _renameat2_dfd(
                                q_dfd_op,
                                rb_nm,
                                q_dfd_op,
                                restored_nm,
                                _RENAME_NOREPLACE,
                            )
                        except OSError:
                            pass
                    try:
                        os.fsync(q_dfd_op)
                    except OSError:
                        pass
                    raise
                for rb_nm, _, _, rb_d_i in staged_rollbacks:
                    if not rmtree_nofollow_under_root(
                        root, q_root / rb_nm, expected_dev_ino=rb_d_i
                    ):
                        all_removed_ok = False
                for l_rb_nm, l_rb_di in leftover_confirmed_rbs:
                    if not rmtree_nofollow_under_root(
                        root, q_root / l_rb_nm, expected_dev_ino=l_rb_di
                    ):
                        all_removed_ok = False
            finally:
                try:
                    os.close(q_dfd_op)
                except OSError:
                    pass
            return all_removed_ok

        for nm in names:
            if (
                nm in ("", ".", "..")
                or nm.startswith("unverified_preserved.")
                or nm.startswith(".rb")
            ):
                continue
            parsed = _decode_quarantine_entry_name(nm)
            exp_di: tuple[int, int] | None = None
            if parsed is not None:
                _, q_stag, q_di = parsed
                if suite_tag is not None and q_stag != suite_tag:
                    continue
                exp_di = q_di
            if not rmtree_nofollow_under_root(
                root, q_root / nm, expected_dev_ino=exp_di
            ):
                all_removed_ok = False
        q_dfd_clean = open_nofollow_dir_under_root(root, q_root)
        try:
            rb_leftovers = [
                x for x in os.listdir(q_dfd_clean) if x.startswith(".rb")
            ]
        finally:
            os.close(q_dfd_clean)
        for rbl in rb_leftovers:
            parsed_rbl = _decode_rollback_entry_name(rbl)
            exp_rb_di = parsed_rbl[2] if parsed_rbl is not None else None
            if not rmtree_nofollow_under_root(
                root, q_root / rbl, expected_dev_ino=exp_rb_di
            ):
                all_removed_ok = False
        return all_removed_ok

    if eff_confirmed:
        if scope_dir is None or suite_rel is None:
            return False
        pub_lfd: int | None = None
        try:
            if not already_holding_publish_lock:
                pub_lfd = open_nofollow_file_under_root(
                    root,
                    root / "target" / "publish_report.lock",
                    os.O_RDWR | os.O_CREAT,
                    0o644,
                    create_dirs=True,
                )
                fcntl.flock(pub_lfd, fcntl.LOCK_EX)
            with _open_leased_confirmed_disqualifications(
                root, scope_dir
            ) as (confirmed_pairs, verify_still_current):
                if (
                    require_confirmed_pair is not None
                    and require_confirmed_pair not in confirmed_pairs
                ):
                    return False
                confirmed_hashes = {
                    _quarantine_pair_digest(suite_rel, cr, ii)
                    for cr, ii in confirmed_pairs
                }
                return _run_sweep(confirmed_hashes, verify_still_current)
        except (OSError, UnicodeDecodeError, ValueError):
            return False
        finally:
            if pub_lfd is not None:
                try:
                    fcntl.flock(pub_lfd, fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    os.close(pub_lfd)
                except OSError:
                    pass
    try:
        return _run_sweep(set(), None)
    except OSError:
        return False


def quarantine_run_dir_under_root(
    root: pathlib.Path,
    target_dir: pathlib.Path,
    *,
    expected_dev_ino: tuple[int, int] | None = None,
    intent_id: str | None = None,
) -> tuple[bool, pathlib.Path | None]:
    """Atomically move a verified `target_dir` out of `data/results/` into
    `target/.disqualify_quarantine/` via `renameat2(RENAME_NOREPLACE)` + post-rename inode
    verification + `fsync`, using a fixed-length (<160-byte, `NAME_MAX`-safe) SHA-256 +
    `(st_dev, st_ino)` quarantine name so deletion also enforces `expected_dev_ino`."""
    try:
        rel_parts = target_dir.relative_to(root).parts
    except ValueError:
        return False, None
    if not rel_parts or any(p in ("", ".", "..") for p in rel_parts):
        return False, None
    try:
        parent_dfd = open_nofollow_dir_under_root(root, target_dir.parent)
    except OSError:
        return False, None
    q_dfd: int | None = None
    leaf = rel_parts[-1]
    suite_rel = "/".join(rel_parts[:-1])
    try:
        try:
            st = os.stat(leaf, dir_fd=parent_dfd, follow_symlinks=False)
        except FileNotFoundError:
            return True, None
        if not stat.S_ISDIR(st.st_mode):
            return False, None
        got_di = (int(st.st_dev), int(st.st_ino))
        if expected_dev_ino is not None and got_di != expected_dev_ino:
            return False, None
        leaf_dfd = os.open(
            leaf, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_dfd
        )
        try:
            leaf_st = os.fstat(leaf_dfd)
            if (int(leaf_st.st_dev), int(leaf_st.st_ino)) != got_di:
                return False, None
        finally:
            os.close(leaf_dfd)
        q_root = root / "target" / ".disqualify_quarantine"
        q_dfd = open_nofollow_dir_under_root(root, q_root, create_dirs=True)
        if int(os.fstat(q_dfd).st_dev) != got_di[0]:
            return False, None
        pair_hash = _quarantine_pair_digest(suite_rel, leaf, intent_id or "")
        stag = _quarantine_suite_tag(suite_rel)
        q_name = (
            f"q4_{pair_hash}_{stag}_{got_di[0]}_{got_di[1]}"
            f"_{os.getpid()}.{uuid.uuid4().hex[:16]}"
        )
        _renameat2_dfd(parent_dfd, leaf, q_dfd, q_name, _RENAME_NOREPLACE)
        moved_st = os.stat(q_name, dir_fd=q_dfd, follow_symlinks=False)
        if (
            not stat.S_ISDIR(moved_st.st_mode)
            or (int(moved_st.st_dev), int(moved_st.st_ino)) != got_di
        ):
            try:
                _renameat2_dfd(
                    q_dfd, q_name, parent_dfd, leaf, _RENAME_NOREPLACE
                )
            except OSError:
                pres_name = f"unverified_preserved.{leaf[:48]}.{os.getpid()}.{uuid.uuid4().hex[:16]}"
                try:
                    _renameat2_dfd(
                        q_dfd, q_name, q_dfd, pres_name, _RENAME_NOREPLACE
                    )
                except OSError:
                    pass
            try:
                os.fsync(parent_dfd)
                os.fsync(q_dfd)
            except OSError:
                pass
            return False, None
        os.fsync(parent_dfd)
        os.fsync(q_dfd)
        return True, q_root / q_name
    except OSError:
        return False, None
    finally:
        if q_dfd is not None:
            os.close(q_dfd)
        os.close(parent_dfd)


def read_nofollow_file_under_root(
    root: pathlib.Path,
    target_file: pathlib.Path,
    *,
    expected_parent_dev_ino: tuple[int, int] | None = None,
) -> str:
    ffd = open_nofollow_file_under_root(
        root,
        target_file,
        os.O_RDONLY | getattr(os, "O_NONBLOCK", 0),
        0o644,
        create_dirs=False,
        expected_parent_dev_ino=expected_parent_dev_ino,
    )
    try:
        fst = os.fstat(ffd)
        if not stat.S_ISREG(fst.st_mode):
            raise OSError(errno.EINVAL, f"{target_file} is not a regular file")
        chunks: list[bytes] = []
        while True:
            buf = os.read(ffd, 65536)
            if not buf:
                break
            chunks.append(buf)
        return b"".join(chunks).decode("utf-8", errors="strict")
    finally:
        os.close(ffd)


def open_nofollow_file_under_root(
    root: pathlib.Path,
    target_file: pathlib.Path,
    flags: int,
    mode: int = 0o644,
    *,
    create_dirs: bool = False,
    expected_parent_dev_ino: tuple[int, int] | None = None,
) -> int:
    if os.path.islink(root):
        raise OSError(errno.ELOOP, f"symbolic link is forbidden at root: {root}")
    rel_parts = target_file.relative_to(root).parts
    if not rel_parts or any(p in ("", ".", "..") for p in rel_parts):
        raise OSError(errno.EINVAL, f"invalid relative path {rel_parts!r} under {root}")
    dfd = os.open(str(root), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for dname in rel_parts[:-1]:
            try:
                next_dfd = os.open(
                    dname, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dfd
                )
            except FileNotFoundError:
                if not create_dirs:
                    raise
                try:
                    os.mkdir(dname, 0o755, dir_fd=dfd)
                except FileExistsError:
                    pass
                next_dfd = os.open(
                    dname, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dfd
                )
            os.close(dfd)
            dfd = next_dfd
        if expected_parent_dev_ino is not None:
            pst = os.fstat(dfd)
            if (int(pst.st_dev), int(pst.st_ino)) != expected_parent_dev_ino:
                raise OSError(
                    errno.ELOOP,
                    f"parent directory inode changed for {target_file}",
                )
        leaf_name = rel_parts[-1]
        try:
            lst = os.stat(leaf_name, dir_fd=dfd, follow_symlinks=False)
        except FileNotFoundError:
            lst = None
        if lst is not None and not stat.S_ISREG(lst.st_mode):
            raise OSError(
                errno.ELOOP if stat.S_ISLNK(lst.st_mode) else errno.EINVAL,
                f"{target_file} must be a regular file",
            )
        ffd = os.open(
            leaf_name,
            flags | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0),
            mode,
            dir_fd=dfd,
        )
        fst = os.fstat(ffd)
        if not stat.S_ISREG(fst.st_mode):
            os.close(ffd)
            raise OSError(errno.EINVAL, f"{target_file} must be a regular file")
        if flags & os.O_CREAT:
            os.fsync(dfd)
        return ffd
    finally:
        os.close(dfd)


def write_all_fd(fd: int, payload: bytes) -> None:
    view = memoryview(payload)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("short/zero write")
        view = view[written:]


def write_nofollow_file_under_root(
    root: pathlib.Path,
    target_file: pathlib.Path,
    text: str,
    *,
    expected_parent_dev_ino: tuple[int, int] | None = None,
) -> None:
    ffd = open_nofollow_file_under_root(
        root,
        target_file,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o644,
        create_dirs=False,
        expected_parent_dev_ino=expected_parent_dev_ino,
    )
    try:
        write_all_fd(ffd, text.encode("utf-8"))
        os.fsync(ffd)
    finally:
        os.close(ffd)


def _run_all_cleanups(callbacks: list) -> None:
    pending_exc: BaseException | None = None
    for cb in callbacks:
        try:
            cb()
        except OSError:
            pass
        except BaseException as exc:
            if pending_exc is None:
                pending_exc = exc
    if pending_exc is not None:
        raise pending_exc


def append_premeasurement_ledger_row(
    ledger_path: pathlib.Path,
    row: dict[str, object],
    *,
    root: pathlib.Path | None = None,
    already_holding_publish_lock: bool = False,
) -> None:
    eff_root = root
    if eff_root is None:
        if len(ledger_path.parts) >= 6 and ledger_path.parts[-5:-3] == ("data", "results"):
            eff_root = ledger_path.parents[4]
        else:
            eff_root = ledger_path.parent
    line_bytes = (json.dumps(row, sort_keys=True) + "\n").encode("utf-8")
    may_be_installed = False
    try:
        pub_lfd: int | None = None
        if not already_holding_publish_lock:
            pub_lfd = open_nofollow_file_under_root(
                eff_root,
                eff_root / "target" / "publish_report.lock",
                os.O_RDWR | os.O_CREAT,
                0o644,
                create_dirs=True,
            )
            try:
                fcntl.flock(pub_lfd, fcntl.LOCK_EX)
            except BaseException:
                os.close(pub_lfd)
                raise
        try:
            s_dfd = open_nofollow_dir_under_root(
                eff_root, ledger_path.parent, create_dirs=True
            )
            cas_root_dfd: int | None = None
            cas_dfd: int | None = None
            cas_sub_name = f"txn.{os.getpid()}.{uuid.uuid4().hex}"
            try:
                lname = ledger_path.name
                if lname in ("", ".", "..") or "/" in lname or "\\" in lname:
                    raise OSError(errno.EINVAL, f"invalid ledger filename: {ledger_path}")
                rflags = (
                    os.O_RDONLY
                    | getattr(os, "O_NOFOLLOW", 0)
                    | getattr(os, "O_NONBLOCK", 0)
                )
                prev_state: tuple[bytes, tuple[int, int]] | None = None
                try:
                    rfd = os.open(lname, rflags, dir_fd=s_dfd)
                except FileNotFoundError:
                    existing_bytes = b""
                else:
                    try:
                        rst = os.fstat(rfd)
                        if not stat.S_ISREG(rst.st_mode):
                            raise OSError(
                                errno.EINVAL, f"non-regular pairing ledger: {ledger_path}"
                            )
                        chunks: list[bytes] = []
                        while True:
                            ch = os.read(rfd, 65536)
                            if not ch:
                                break
                            chunks.append(ch)
                        existing_bytes = b"".join(chunks)
                        prev_state = (
                            existing_bytes,
                            (int(rst.st_dev), int(rst.st_ino)),
                        )
                    finally:
                        os.close(rfd)
                if existing_bytes and not existing_bytes.endswith(b"\n"):
                    raise OSError(
                        errno.EINVAL,
                        f"corrupt trailing partial line in {ledger_path}",
                    )

                cas_root = eff_root / "target" / ".cas"
                cas_root_dfd = open_nofollow_dir_under_root(
                    eff_root, cas_root, create_dirs=True
                )
                if int(os.fstat(cas_root_dfd).st_dev) != int(os.fstat(s_dfd).st_dev):
                    raise OSError(
                        errno.EXDEV,
                        f"{cas_root} and {ledger_path.parent} must reside on the same filesystem",
                    )
                os.mkdir(cas_sub_name, 0o700, dir_fd=cas_root_dfd)
                cas_dfd = os.open(
                    cas_sub_name,
                    os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0),
                    dir_fd=cas_root_dfd,
                )

                new_payload = existing_bytes + line_bytes
                tmp_name = "ledger.new"
                tflags = (
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | getattr(os, "O_NOFOLLOW", 0)
                )
                tfd = os.open(tmp_name, tflags, 0o644, dir_fd=cas_dfd)
                closed_tfd = False
                try:
                    write_all_fd(tfd, new_payload)
                    os.fsync(tfd)
                    tst = os.fstat(tfd)
                    tmp_di = (int(tst.st_dev), int(tst.st_ino))
                    os.close(tfd)
                    closed_tfd = True
                    # Arm may_be_installed BEFORE renameat2 so an asynchronous KeyboardInterrupt
                    # right after the kernel rename succeeds can never unlink an exchanged file
                    # or escape without AmbiguousLedgerAppendError.
                    may_be_installed = True
                    try:
                        _renameat2_dfd(
                            cas_dfd,
                            tmp_name,
                            s_dfd,
                            lname,
                            _RENAME_NOREPLACE if prev_state is None else _RENAME_EXCHANGE,
                        )
                    except OSError:
                        try:
                            cur_lst = os.stat(lname, dir_fd=s_dfd, follow_symlinks=False)
                            if (int(cur_lst.st_dev), int(cur_lst.st_ino)) != tmp_di:
                                may_be_installed = False
                        except FileNotFoundError:
                            may_be_installed = False
                        except OSError:
                            pass
                        raise
                    if prev_state is not None and not _try_leased_match_and_unlink_at_dfd(
                        cas_dfd, tmp_name, {prev_state}
                    ):
                        owned_new = {(new_payload, tmp_di)}
                        try:
                            _renameat2_dfd(
                                cas_dfd, tmp_name, s_dfd, lname, _RENAME_EXCHANGE
                            )
                            if not _try_leased_match_and_unlink_at_dfd(
                                cas_dfd, tmp_name, owned_new
                            ):
                                _renameat2_dfd(
                                    cas_dfd, tmp_name, s_dfd, lname, _RENAME_EXCHANGE
                                )
                                if not _try_leased_match_and_unlink_at_dfd(
                                    cas_dfd, tmp_name, owned_new
                                ):
                                    pres_l = f"{lname}.preserved-external.{os.getpid()}.{uuid.uuid4().hex[:8]}"
                                    try:
                                        _renameat2_dfd(
                                            cas_dfd,
                                            tmp_name,
                                            s_dfd,
                                            pres_l,
                                            _RENAME_NOREPLACE,
                                        )
                                    except OSError:
                                        pass
                        except OSError:
                            pass
                        raise AmbiguousLedgerAppendError(
                            errno.EAGAIN,
                            f"concurrent uncoordinated modification or open writer detected on {ledger_path}",
                        )
                except BaseException:
                    if not closed_tfd:
                        try:
                            os.close(tfd)
                        except OSError:
                            pass
                    if not may_be_installed:
                        try:
                            os.unlink(tmp_name, dir_fd=cas_dfd)
                        except OSError:
                            pass
                    raise

                os.fsync(s_dfd)
                vflags = (
                    os.O_RDONLY
                    | getattr(os, "O_NOFOLLOW", 0)
                    | getattr(os, "O_NONBLOCK", 0)
                )
                vfd = os.open(lname, vflags, dir_fd=s_dfd)
                vleased = False
                try:
                    vst = os.fstat(vfd)
                    if (
                        not stat.S_ISREG(vst.st_mode)
                        or (int(vst.st_dev), int(vst.st_ino)) != tmp_di
                    ):
                        raise AmbiguousLedgerAppendError(
                            errno.EAGAIN,
                            f"concurrent external replacement detected on {ledger_path} after append",
                        )
                    fcntl.fcntl(vfd, _F_SETSIG, signal.SIGURG)
                    fcntl.fcntl(vfd, _F_SETLEASE, fcntl.F_RDLCK)
                    vleased = True
                    vchunks_post: list[bytes] = []
                    while True:
                        vbuf2 = os.read(vfd, 65536)
                        if not vbuf2:
                            break
                        vchunks_post.append(vbuf2)
                    leased_bytes = b"".join(vchunks_post)
                    vdent = os.stat(lname, dir_fd=s_dfd, follow_symlinks=False)
                    if (
                        (int(vdent.st_dev), int(vdent.st_ino)) != tmp_di
                        or leased_bytes != new_payload
                    ):
                        raise AmbiguousLedgerAppendError(
                            errno.EAGAIN,
                            f"concurrent external modification detected on {ledger_path} after append",
                        )
                finally:
                    v_cleanups = []
                    if vleased:
                        v_cleanups.append(
                            lambda: fcntl.fcntl(vfd, _F_SETLEASE, fcntl.F_UNLCK)
                        )
                    v_cleanups.append(lambda: os.close(vfd))
                    _run_all_cleanups(v_cleanups)
            finally:
                inner_cleanups = []
                if cas_dfd is not None:
                    inner_cleanups.append(lambda: os.close(cas_dfd))
                if cas_root_dfd is not None:
                    inner_cleanups.append(
                        lambda: os.rmdir(cas_sub_name, dir_fd=cas_root_dfd)
                    )
                    inner_cleanups.append(lambda: os.close(cas_root_dfd))
                inner_cleanups.append(lambda: os.close(s_dfd))
                _run_all_cleanups(inner_cleanups)
        finally:
            if pub_lfd is not None:
                _run_all_cleanups(
                    [
                        lambda: fcntl.flock(pub_lfd, fcntl.LOCK_UN),
                        lambda: os.close(pub_lfd),
                    ]
                )
    except AmbiguousLedgerAppendError:
        raise
    except BaseException as exc:
        if may_be_installed:
            raise AmbiguousLedgerAppendError(
                getattr(exc, "errno", None) or errno.EINTR,
                f"ambiguous post-install ledger state or interruption on {ledger_path}: {exc!r}",
            ) from exc
        raise


def extract_t0_baseline_arg(argv: list[str]) -> tuple[str | None, list[str]]:
    explicit: str | None = None
    forwarded: list[str] = []
    idx = 0
    while idx < len(argv):
        tok = argv[idx]
        if tok == "--t0-baseline":
            if idx + 1 >= len(argv):
                sys.exit("ERROR: --t0-baseline requires a run directory path")
            explicit = argv[idx + 1]
            idx += 2
            continue
        if tok.startswith("--t0-baseline="):
            explicit = tok.split("=", 1)[1]
            idx += 1
            continue
        forwarded.append(tok)
        idx += 1
    return explicit, forwarded


def parse_candidate_run_params(root: pathlib.Path, argv: list[str]) -> argparse.Namespace:
    checker = load_script_module(root, "check_t0_gates")
    campaign_yaml = root / "benchmarks" / "campaign.yaml"
    try:
        checker.reject_symlinks_along_path(campaign_yaml)
        campaign_cfg = yaml.safe_load(checker._read_regular_utf8_nofollow(campaign_yaml))
    except (OSError, UnicodeDecodeError, ValueError, yaml.YAMLError) as exc:
        sys.exit(f"ERROR: invalid or unreadable {campaign_yaml}: {exc}")
    timing_cfg = campaign_cfg.get("timing") or {}
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("profile", nargs="?")
    ap.add_argument("suite_id", nargs="?")
    ap.add_argument("--checkout", default=str(root / "extern" / "pencil-rs"))
    ap.add_argument("--upstream", default=None)
    ap.add_argument("--reps", type=int, default=int(timing_cfg.get("reps", 7)))
    ap.add_argument("--aa", type=int, default=int(timing_cfg.get("aa", 2)))
    ap.add_argument("--prime-ms", type=int, default=int(timing_cfg.get("prime_ms", 250)))
    ap.add_argument("--regimes", default=None)
    ap.add_argument("--families", default=None)
    ap.add_argument("--shapes", default=None)
    ap.add_argument("--threads", default=None)
    ap.add_argument("--dtypes", default=None)
    ap.add_argument("--engines", default=None)
    ap.add_argument("--vendor", default=None)
    ap.add_argument("--external-provider-json", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--no-publish", action="store_true")
    ap.add_argument("--pre-release", action="store_true")
    ap.add_argument("--allow-local-commits", action="store_true")
    known, _ = ap.parse_known_args(argv)
    if known.suite_id:
        try:
            toolkit_descriptor.set_root(root)
            known.suite_id = toolkit_descriptor.current().canonical_suite(known.suite_id)
        except Exception:  # noqa: BLE001
            pass
    return known


def select_premeasurement_t0_baseline(
    root: pathlib.Path,
    checker,
    recorder,
    profile: str,
    suite_id: str,
    t0_sha: str,
    explicit_t0: str | None,
    all_policies_before: dict[str, dict[str, str]],
    *,
    candidate_args: list[str] | None = None,
    now_utc: datetime.datetime | None = None,
    live_host: dict | None = None,
    live_rustc_first: str | None = None,
) -> tuple[pathlib.Path, str, str | None]:
    suite_path = root / "benchmarks" / "suites" / f"{suite_id}.yaml"
    try:
        checker.reject_symlinks_along_path(suite_path)
        suite_bytes = checker._read_regular_bytes_nofollow(suite_path)
    except FileNotFoundError:
        sys.exit(f"ERROR: suite file not found: {suite_path}")
    except (OSError, ValueError) as exc:
        sys.exit(f"ERROR: unreadable or non-regular suite file {suite_path}: {exc}")
    suite_sha = hashlib.sha256(suite_bytes).hexdigest()
    suite_cfg = yaml.safe_load(suite_bytes.decode("utf-8"))
    suite_runs = suite_cfg.get("runs") or []
    declared_threads: list[int] = []
    for rb in suite_runs:
        for t in rb.get("threads") or []:
            ti = int(t)
            if ti not in declared_threads:
                declared_threads.append(ti)
    declared_dtypes = [str(x) for x in (suite_runs[0].get("dtypes") if suite_runs else [])]
    declared_engines = [str(x) for x in (suite_runs[0].get("engines") if suite_runs else [])]

    params = parse_candidate_run_params(root, candidate_args or [profile, suite_id])
    if params.regimes is not None or params.families is not None or params.shapes is not None:
        sys.exit(
            "ERROR: subset overrides (--regimes, --families, --shapes) are not permitted "
            "when recording a T0-gated candidate run"
        )
    want_threads = (
        [int(x.strip()) for x in str(params.threads).split(",") if x.strip()]
        if params.threads is not None
        else list(declared_threads)
    )
    if want_threads != declared_threads:
        sys.exit(
            f"ERROR: candidate --threads {want_threads} does not match declared suite threads {declared_threads} in order"
        )
    want_dtypes = (
        [x.strip() for x in str(params.dtypes).split(",") if x.strip()]
        if params.dtypes is not None
        else declared_dtypes
    )
    want_engines = (
        [x.strip() for x in str(params.engines).split(",") if x.strip()]
        if params.engines is not None
        else declared_engines
    )
    want_reps = int(params.reps)
    want_aa = int(params.aa)
    want_prime_ms = int(params.prime_ms)
    want_idle_s = int(os.environ.get("PINNED_IDLE_SECONDS", 3))
    want_max_busy_pct = round(float(os.environ.get("PINNED_MAX_BUSY", 0.05)) * 100, 3)

    suite_dir = (root / "data" / "results" / profile / suite_id).resolve()
    gates_yaml = root / "benchmarks" / "t0-gates.yaml"
    has_git = (root / ".git").exists()
    auth_ref: str | None = None
    current_harness_head: str | None = None
    if has_git:
        dirty_proc = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "status",
                "--porcelain",
                "--untracked-files=no",
                "--",
                "benchmarks/t0-gates.yaml",
                "benchmarks/suites",
                *checker.MEASUREMENT_HARNESS_PATHS,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if dirty_proc.returncode != 0 or dirty_proc.stdout.strip():
            sys.exit(
                "ERROR: tracked harness/gate/suite files have uncommitted modifications:\n"
                f"{dirty_proc.stdout.strip()}"
            )
        h_proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if h_proc.returncode == 0 and h_proc.stdout.strip():
            current_harness_head = h_proc.stdout.strip()
        try:
            auth_ref = checker.resolve_trusted_main_ref(root)
        except ValueError as exc:
            sys.exit(f"ERROR: {exc}")

    try:
        gates_cfg, gates_src = checker.load_gates_config_dict(
            gates_yaml, root, trusted_gates_ref=auth_ref
        )
        _, _, thresh = checker.validate_gates_config(gates_cfg, gates_src)
        approved_shas = checker.parse_approved_suite_sha256(gates_cfg, gates_src)
        active_t0 = checker.parse_active_t0_baselines(gates_cfg, gates_src)
        if auth_ref is not None:
            checker.reject_symlinks_along_path(gates_yaml)
            wt_cfg = yaml.safe_load(checker._read_regular_utf8_nofollow(gates_yaml))
            checker.validate_gates_config(wt_cfg, gates_yaml)
            wt_active = checker.parse_active_t0_baselines(wt_cfg, gates_yaml)
            if wt_active.get((profile, suite_id)) != active_t0.get((profile, suite_id)):
                sys.exit(
                    f"ERROR: working-tree {gates_yaml} active_t0_baselines[{profile!r}][{suite_id!r}] "
                    f"differs from {auth_ref}; fetch/rebase onto {auth_ref} first"
                )
    except (OSError, UnicodeDecodeError, ValueError, yaml.YAMLError) as exc:
        sys.exit(f"ERROR: {exc}")

    if suite_sha not in approved_shas.get(suite_id, set()):
        sys.exit(
            f"ERROR: suite {suite_id!r} SHA-256 {suite_sha} is not approved in {gates_src} approved_suite_sha256"
        )
    if (profile, suite_id) not in active_t0:
        sys.exit(
            f"ERROR: {gates_src} active_t0_baselines has no registered T0 baseline for "
            f"({profile!r}, {suite_id!r}); record T0 and land it on main via scripts/pin_active_t0.py first"
        )
    auth_t0_name, auth_t0_sha = active_t0[(profile, suite_id)]
    max_age_hours = float(thresh.get("max_paired_baseline_age_hours", 72.0))
    eff_now_utc = now_utc or datetime.datetime.now(datetime.timezone.utc)
    reg_commit: str | None = None
    reg_commit_ts: datetime.datetime | None = None
    if has_git and auth_ref is not None:
        try:
            reg_commit, reg_commit_ts = checker.find_active_t0_registration_commit(
                root, auth_ref, profile, suite_id, auth_t0_name, auth_t0_sha
            )
        except ValueError as exc:
            sys.exit(f"ERROR: {exc}")
        anc_proc = subprocess.run(
            ["git", "-C", str(root), "merge-base", "--is-ancestor", reg_commit, "HEAD"],
            capture_output=True,
            check=False,
        )
        if anc_proc.returncode != 0:
            sys.exit(
                f"ERROR: T0 registration commit {reg_commit} on {auth_ref} is not an ancestor of HEAD; "
                f"rebase onto {auth_ref} before measuring a candidate"
            )
        if eff_now_utc < reg_commit_ts:
            sys.exit(
                f"ERROR: current timestamp ({eff_now_utc.isoformat()}) precedes T0 registration commit "
                f"{reg_commit[:12]} timestamp ({reg_commit_ts.isoformat()})"
            )

    eff_live_host = live_host if live_host is not None else recorder.collect_live_host_state("/")
    if live_rustc_first is None:
        rustc_proc = subprocess.run(["rustc", "-Vv"], capture_output=True, text=True, check=False)
        eff_rustc_first = (
            rustc_proc.stdout.splitlines()[0].strip()
            if rustc_proc.returncode == 0 and rustc_proc.stdout.strip()
            else None
        )
    else:
        eff_rustc_first = live_rustc_first

    def validate_candidate_t0(t0_dir: pathlib.Path):
        t0_dir = t0_dir.resolve()
        if t0_dir.parent != suite_dir:
            raise ValueError(f"T0 baseline {t0_dir} is not under {suite_dir}")
        gpath = t0_dir / "gates.json"
        t0_blobs: dict[str, bytes] = {}
        b_manifest, _, b_status, _ = checker.load_run_dir(
            "baseline",
            t0_dir,
            root,
            approved_suite_shas=approved_shas,
            out_evidence_blobs=t0_blobs,
        )
        lib = b_manifest.get("library") or {}
        if lib.get("commit") != t0_sha or lib.get("dirty") is not False:
            raise ValueError(f"{t0_dir} is not a clean T0 ({t0_sha[:12]}) run")
        if b_manifest.get("suite_sha256") != suite_sha:
            raise ValueError(
                f"{t0_dir} suite_sha256={b_manifest.get('suite_sha256')!r} != {suite_sha!r}"
            )
        if current_harness_head is not None:
            b_h = str((b_manifest.get("harness") or {}).get("commit") or "")
            ok_h, h_err = checker.harness_measurement_sources_match(
                root, b_h, current_harness_head
            )
            if not ok_h:
                raise ValueError(f"{t0_dir}: {h_err}")
        b_host = b_manifest.get("host") or {}
        for hkey in ("hostname", "cpu", "arch", "logical_cpus", "numa", "power"):
            if b_host.get(hkey) != eff_live_host.get(hkey):
                raise ValueError(
                    f"{t0_dir} host.{hkey}={b_host.get(hkey)!r} != live {eff_live_host.get(hkey)!r}"
                )
        b_tp = b_manifest.get("timing_policy") or {}
        if int(b_tp.get("repetitions", -1)) != want_reps:
            raise ValueError(
                f"{t0_dir} repetitions={b_tp.get('repetitions')} != candidate --reps={want_reps}"
            )
        if int(b_tp.get("minimum_untimed_priming_ms", -1)) != want_prime_ms:
            raise ValueError(
                f"{t0_dir} minimum_untimed_priming_ms={b_tp.get('minimum_untimed_priming_ms')} != candidate --prime-ms={want_prime_ms}"
            )
        b_rs = b_manifest.get("run_spec") or {}
        if int(b_rs.get("aa", -1)) != want_aa:
            raise ValueError(f"{t0_dir} aa={b_rs.get('aa')} != candidate --aa={want_aa}")
        if b_rs.get("dtypes") != want_dtypes:
            raise ValueError(f"{t0_dir} dtypes={b_rs.get('dtypes')} != candidate {want_dtypes}")
        if b_rs.get("engines") != want_engines:
            raise ValueError(f"{t0_dir} engines={b_rs.get('engines')} != candidate {want_engines}")
        b_thr = b_manifest.get("threads") or {}
        if b_thr.get("counts") != want_threads:
            raise ValueError(
                f"{t0_dir} threads.counts={b_thr.get('counts')} != candidate {want_threads}"
            )
        b_guards = b_manifest.get("guards") or {}
        if b_guards.get("idle_window_seconds") != want_idle_s:
            raise ValueError(
                f"{t0_dir} guards.idle_window_seconds={b_guards.get('idle_window_seconds')} != {want_idle_s}"
            )
        if b_guards.get("max_busy_percent") != want_max_busy_pct:
            raise ValueError(
                f"{t0_dir} guards.max_busy_percent={b_guards.get('max_busy_percent')} != {want_max_busy_pct}"
            )
        b_gmeta, _ = checker.load_and_verify_gates_file(
            "baseline",
            t0_dir,
            gpath,
            b_manifest,
            b_status,
            out_evidence_blobs=t0_blobs,
        )
        if eff_rustc_first is not None and b_gmeta.get("build_rustc") != eff_rustc_first:
            raise ValueError(
                f"{t0_dir} build_rustc={b_gmeta.get('build_rustc')!r} != live {eff_rustc_first!r}"
            )
        raw_sets = b_thr.get("cpu_sets") or {}
        measured_t0_cpus = sorted(
            {c for spec in raw_sets.values() for c in recorder.parse_cpu_list(str(spec))}
        )
        want_pols = {str(c): all_policies_before.get(str(c), {}) for c in measured_t0_cpus}
        recorder.validate_required_cpu_policies("live pre-run", want_pols, measured_t0_cpus)
        if b_gmeta.get("measured_cpu_policies") != want_pols:
            raise ValueError(
                f"{t0_dir} measured_cpu_policies do not match current live measured CPU policies"
            )
        ts_dt = checker.parse_aware_iso_timestamp("baseline", b_manifest.get("timestamp"))
        if reg_commit_ts is not None and reg_commit_ts < ts_dt.replace(microsecond=0):
            raise ValueError(
                f"{t0_dir} timestamp {b_manifest.get('timestamp')} is after T0 registration commit "
                f"{reg_commit} ({reg_commit_ts.isoformat()})"
            )
        delta_h = (eff_now_utc - ts_dt).total_seconds() / 3600.0
        if delta_h < -0.05 or delta_h > max_age_hours:
            raise ValueError(
                f"{t0_dir} timestamp {b_manifest.get('timestamp')} outside [0, {max_age_hours}]h window"
            )
        ev_sha = checker.compute_t0_evidence_sha256(
            t0_dir, preloaded_blobs=t0_blobs
        )
        return ts_dt, str(b_manifest.get("timestamp")), t0_dir, ev_sha

    if explicit_t0 is not None:
        exp_path = pathlib.Path(explicit_t0)
        if not exp_path.is_dir() and (suite_dir / explicit_t0).is_dir():
            exp_path = suite_dir / explicit_t0
        if exp_path.resolve().name != auth_t0_name:
            sys.exit(
                f"ERROR: --t0-baseline {exp_path.name!r} does not match active_t0_baselines "
                f"{auth_t0_name!r} in {gates_yaml}"
            )
    target_t0_dir = suite_dir / auth_t0_name
    if not target_t0_dir.is_dir():
        sys.exit(
            f"ERROR: active_t0_baselines directory {target_t0_dir} not found; "
            "record and commit the T0 baseline before measuring a non-T0 candidate"
        )
    try:
        _, _, chosen_dir, chosen_sha = validate_candidate_t0(target_t0_dir)
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"ERROR: active T0 baseline {target_t0_dir} failed pre-measurement check: {exc}")
    if chosen_sha != auth_t0_sha:
        sys.exit(
            f"ERROR: active T0 baseline {chosen_dir} evidence SHA-256 {chosen_sha} != "
            f"active_t0_baselines {auth_t0_sha}"
        )
    return chosen_dir, chosen_sha, reg_commit


def acquire_wrapper_lock(root: pathlib.Path) -> int | None:
    wrapper_lock_path = root / "target" / "record_run_wrapper.lock"
    wrapper_lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(wrapper_lock_path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
            return None
        raise
    return fd


def release_wrapper_lock(fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


VALID_RUN_LABEL_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def validate_run_label(raw_label: object) -> None:
    if raw_label is None:
        return
    if (
        not isinstance(raw_label, str)
        or not raw_label
        or raw_label == "."
        or ".." in raw_label
        or not VALID_RUN_LABEL_RE.fullmatch(raw_label)
    ):
        raise ValueError(
            f"invalid --label {raw_label!r}; label must match ^[A-Za-z0-9._-]+$ with no '/' or '..'"
        )


def fixed_gate_lock_path_for_out_file(
    root: pathlib.Path, resolved_out_file: pathlib.Path
) -> pathlib.Path:
    digest = hashlib.sha256(str(resolved_out_file).encode("utf-8")).hexdigest()[:24]
    return root / "target" / "locks" / f"record-gates-{digest}.lock"


def fixed_gate_lock_path(root: pathlib.Path, target: pathlib.Path) -> pathlib.Path:
    resolved = target.resolve()
    eff_target = (resolved / "gates.json") if resolved.is_dir() else resolved
    return fixed_gate_lock_path_for_out_file(root, eff_target)


def try_acquire_per_run_gate_lock(root: pathlib.Path, run_dir: pathlib.Path) -> int | None:
    lock_path = fixed_gate_lock_path_for_out_file(root, (run_dir / "gates.json").resolve())
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
            return None
        raise
    return fd


def acquire_per_run_gate_lock_blocking(root: pathlib.Path, run_dir: pathlib.Path) -> int:
    lock_path = fixed_gate_lock_path_for_out_file(root, (run_dir / "gates.json").resolve())
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
    except BaseException:
        os.close(fd)
        raise
    return fd


def release_per_run_gate_lock(fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


_TOOLKIT_CHILD_RUNNER = """\
import json
import os
import pathlib
import signal
import sys
from campaign_toolkit.record_run import main as toolkit_record_main

root = pathlib.Path(sys.argv[1]).resolve()
marker_path = pathlib.Path(sys.argv[2]).resolve()
record_args = list(sys.argv[3:])
raw_user_argv = os.environ.pop("PBENCH_RECORD_USER_ARGV_JSON", "")
if raw_user_argv:
    sys.argv = list(json.loads(raw_user_argv))


def verify_unlinked_data_results_root() -> pathlib.Path:
    for rel_sub in (pathlib.Path("data"), pathlib.Path("data") / "results"):
        cand = root / rel_sub
        if os.path.islink(cand):
            sys.exit(f"ERROR: symbolic link is forbidden at evidence root: {cand}")
    return root / "data" / "results"


data_results_root = verify_unlinked_data_results_root()
orig_mkdir = pathlib.Path.mkdir
has_sigmask = hasattr(signal, "pthread_sigmask") and hasattr(signal, "SIG_BLOCK")
block_set = {signal.SIGINT, signal.SIGTERM} if has_sigmask else set()


def resolve_checking_data_symlinks(raw_p: pathlib.Path) -> pathlib.Path:
    verify_unlinked_data_results_root()
    abs_start = raw_p if raw_p.is_absolute() else (pathlib.Path(os.getcwd()) / raw_p)
    cur = pathlib.Path("/")
    pending = list(abs_start.parts[1:])
    hops = 0
    while pending:
        part = pending.pop(0)
        if part in ("", "."):
            continue
        if part == "..":
            if cur.is_relative_to(data_results_root):
                sys.exit(
                    f"ERROR: '..' traversal inside {data_results_root} is forbidden: {raw_p}"
                )
            cur = cur.parent
            continue
        nxt = cur / part
        is_last = len(pending) == 0
        if os.path.islink(nxt):
            if cur.is_relative_to(data_results_root) or nxt.is_relative_to(data_results_root):
                sys.exit(f"ERROR: symbolic link is forbidden under data/results: {nxt}")
            if is_last:
                return nxt
            hops += 1
            if hops > 64:
                sys.exit(f"ERROR: symbolic link loop while inspecting {raw_p}")
            ltarget = pathlib.Path(os.readlink(nxt))
            if ltarget.is_absolute():
                cur = pathlib.Path("/")
                pending = [*ltarget.parts[1:], *pending]
            else:
                pending = [*ltarget.parts, *pending]
        else:
            cur = nxt
    return cur


def load_owned_slot_inodes() -> dict[pathlib.Path, tuple[int, int]]:
    owned_map: dict[pathlib.Path, tuple[int, int]] = {}
    if marker_path.is_file():
        for mline in marker_path.read_text(encoding="utf-8", errors="strict").splitlines():
            mparts = mline.strip().split(" ", 2)
            if len(mparts) == 3 and mparts[0].isdigit() and mparts[1].isdigit():
                owned_map[pathlib.Path(mparts[2]).resolve()] = (
                    int(mparts[0]),
                    int(mparts[1]),
                )
    return owned_map


def tracked_mkdir(self, mode=0o777, parents=False, exist_ok=False):
    target = resolve_checking_data_symlinks(pathlib.Path(self))
    rel_depth = 0
    try:
        rel = target.relative_to(data_results_root)
        rel_depth = len(rel.parts)
    except ValueError:
        rel_depth = 0
    if rel_depth > 3:
        # Allow internal toolkit subdirectories ONLY inside a run slot already created by this invocation
        # whose live (st_dev, st_ino) still matches our marker entry!
        run_slot = data_results_root / rel.parts[0] / rel.parts[1] / rel.parts[2]
        owned_map = load_owned_slot_inodes()
        exp_di = owned_map.get(run_slot)
        slot_ok = False
        if exp_di is not None and not os.path.islink(run_slot):
            try:
                slot_st = os.lstat(run_slot)
                slot_ok = (int(slot_st.st_dev), int(slot_st.st_ino)) == exp_di
            except OSError:
                slot_ok = False
        if not slot_ok:
            sys.exit(
                f"ERROR: nested directory creation {target} under unowned run slot {run_slot} is forbidden"
            )
        return orig_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)
    if rel_depth != 3:
        return orig_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)
    if parents and not target.parent.exists():
        orig_mkdir(target.parent, mode=0o777, parents=True, exist_ok=True)
    target = resolve_checking_data_symlinks(pathlib.Path(self))
    if has_sigmask:
        signal.pthread_sigmask(signal.SIG_BLOCK, block_set)
    try:
        try:
            res = orig_mkdir(self, mode=mode, parents=False, exist_ok=False)
        except FileExistsError:
            sys.exit(
                f"ERROR: run directory {target} already exists; refusing to overwrite existing run slot"
            )
        st = os.lstat(target)
        with open(marker_path, "a", encoding="utf-8") as mf:
            mf.write(f"{int(st.st_dev)} {int(st.st_ino)} {target}\\n")
            mf.flush()
            os.fsync(mf.fileno())
        return res
    finally:
        if has_sigmask:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, block_set)


pathlib.Path.mkdir = tracked_mkdir
sys.exit(int(toolkit_record_main(record_args, root=root) or 0))
"""


def probe_toolkit_campaign_lock_free(root: pathlib.Path) -> bool:
    camp_lock_path = root / "target" / "campaign.lock"
    camp_lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(camp_lock_path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                return False
            raise
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    finally:
        os.close(fd)


def disqualify_recorded_candidate_run(
    root: pathlib.Path,
    checker,
    run_dir_arg: str,
    reason: str,
    *,
    _already_locked: bool = False,
) -> int:
    clean_reason = reason.strip()
    if not clean_reason:
        print("ERROR: --disqualify-run requires a non-empty --reason", file=sys.stderr)
        return 1
    abs_root = pathlib.Path(os.path.abspath(str(root)))
    lock_fd: int | None = None
    if not _already_locked:
        lock_fd = acquire_wrapper_lock(abs_root)
        if lock_fd is None:
            print(
                "ERROR: another scripts/record_run.py operation holds target/record_run_wrapper.lock",
                file=sys.stderr,
            )
            return 1
    try:
        if not probe_toolkit_campaign_lock_free(abs_root):
            print(
                "ERROR: another campaign run holds target/campaign.lock; refusing concurrent --disqualify-run",
                file=sys.stderr,
            )
            return 1
        return _disqualify_recorded_candidate_run_locked(abs_root, checker, run_dir_arg, clean_reason)
    finally:
        if lock_fd is not None:
            release_wrapper_lock(lock_fd)


def _acquire_publish_report_lock_blocking(abs_root: pathlib.Path, checker) -> int:
    target_dir = abs_root / "target"
    checker.reject_symlinks_along_path(target_dir, stop_at=abs_root.parent)
    target_dir.mkdir(parents=True, exist_ok=True)
    pub_lock_path = target_dir / "publish_report.lock"
    checker.reject_symlinks_along_path(pub_lock_path, stop_at=abs_root.parent)
    pub_lock_fd = os.open(
        str(pub_lock_path),
        os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
        0o644,
    )
    try:
        if not stat.S_ISREG(os.fstat(pub_lock_fd).st_mode):
            raise OSError(errno.EINVAL, f"non-regular publish lock file: {pub_lock_path}")
        fcntl.flock(pub_lock_fd, fcntl.LOCK_EX)
        return pub_lock_fd
    except BaseException:
        os.close(pub_lock_fd)
        raise


def _find_referencing_published_page(
    abs_root: pathlib.Path,
    checker,
    raw_target: pathlib.Path,
    want_rel: str,
) -> pathlib.Path | None:
    raw_result_root = abs_root / "result"
    if not os.path.lexists(raw_result_root):
        return None
    checker.reject_symlinks_along_path(raw_result_root, stop_at=abs_root.parent)
    if os.path.islink(raw_result_root) or not os.path.isdir(raw_result_root):
        raise ValueError(f"expected non-symlink result directory: {raw_result_root}")
    checker.reject_symlinks_in_subtree(raw_result_root, stop_at=abs_root.parent)
    for md_p in sorted(raw_result_root.rglob("*.md")):
        md_txt = checker._read_regular_utf8_nofollow(md_p)
        first_line = md_txt.splitlines()[0] if md_txt else ""
        m_src = re.match(r"<!-- generated from (\S+)/report\.md by ", first_line)
        if m_src:
            src_rel = m_src.group(1).rstrip("/")
            src_abs = pathlib.Path(os.path.abspath(str(abs_root / src_rel)))
            if (want_rel and src_rel == want_rel) or src_abs == raw_target:
                return md_p
    return None


def _disqualify_recorded_candidate_run_locked(
    abs_root: pathlib.Path,
    checker,
    run_dir_arg: str,
    clean_reason: str,
) -> int:
    data_root = abs_root / "data" / "results"
    arg_path = pathlib.Path(run_dir_arg)
    if ".." in arg_path.parts:
        print(
            f"ERROR: '..' parent traversal is not permitted in --disqualify-run path {run_dir_arg!r}",
            file=sys.stderr,
        )
        return 1
    raw_target = pathlib.Path(
        os.path.abspath(str(arg_path if arg_path.is_absolute() else (abs_root / arg_path)))
    )
    try:
        checker.reject_symlinks_along_path(raw_target, stop_at=abs_root)
        if os.path.lexists(raw_target):
            checker.reject_symlinks_in_subtree(raw_target, stop_at=abs_root)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    try:
        rel_parts = raw_target.relative_to(data_root).parts
    except ValueError:
        print(
            f"ERROR: --disqualify-run target {raw_target} must lie under {data_root}/<profile>/<suite>/<run>",
            file=sys.stderr,
        )
        return 1
    if len(rel_parts) != 3:
        print(
            f"ERROR: --disqualify-run target {raw_target} must have form data/results/<profile>/<suite>/<run>",
            file=sys.stderr,
        )
        return 1
    prof, sid, crun = rel_parts
    gate_lock_fd = try_acquire_per_run_gate_lock(abs_root, raw_target)
    if gate_lock_fd is None:
        print(
            f"ERROR: scripts/record_gates.py holds per-run gate lock for {raw_target}; "
            "refusing concurrent --disqualify-run",
            file=sys.stderr,
        )
        return 1
    pub_lock_fd: int | None = None
    pinned_tdfd: int | None = None
    try:
        try:
            pub_lock_fd = _acquire_publish_report_lock_blocking(abs_root, checker)
        except (ValueError, OSError) as exc:
            print(
                f"ERROR: failed to acquire publication lock before disqualifying {raw_target}: {exc}",
                file=sys.stderr,
            )
            return 1

        pinned_target_di: tuple[int, int] | None = None
        target_manifest_text: str | None = None
        try:
            pinned_tdfd = open_nofollow_dir_under_root(abs_root, raw_target)
            fcntl.flock(pinned_tdfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            tst = os.fstat(pinned_tdfd)
            pinned_target_di = (int(tst.st_dev), int(tst.st_ino))
            target_manifest_text = read_nofollow_file_under_root(
                abs_root,
                raw_target / "run.yaml",
                expected_parent_dev_ino=pinned_target_di,
            )
        except FileNotFoundError:
            if pinned_tdfd is not None:
                os.close(pinned_tdfd)
                pinned_tdfd = None
            if os.path.lexists(raw_target):
                print(
                    f"ERROR: cannot verify candidate run directory {raw_target} (missing run.yaml)",
                    file=sys.stderr,
                )
                return 1
        except (OSError, UnicodeDecodeError) as exc:
            print(
                f"ERROR: refusing to disqualify {raw_target} across symlink, locked, or invalid run directory: {exc}",
                file=sys.stderr,
            )
            return 1

        try:
            ref_md = _find_referencing_published_page(
                abs_root,
                checker,
                raw_target,
                f"data/results/{prof}/{sid}/{crun}",
            )
        except (ValueError, OSError, UnicodeDecodeError) as exc:
            print(
                f"ERROR: failed to inspect published result pages under {abs_root / 'result'} "
                f"before disqualifying {raw_target}: {exc}",
                file=sys.stderr,
            )
            return 1
        if ref_md is not None:
            print(
                f"ERROR: refusing to disqualify candidate run {raw_target} "
                f"referenced by published result page {ref_md}",
                file=sys.stderr,
            )
            return 1

        if (abs_root / ".git").exists():
            try:
                main_sha = checker.resolve_trusted_main_ref(abs_root)
            except ValueError as exc:
                print(
                    f"ERROR: cannot verify canonical main before disqualifying {raw_target}: {exc}",
                    file=sys.stderr,
                )
                return 1
            committed_probe = subprocess.run(
                [
                    "git",
                    "-C",
                    str(abs_root),
                    "ls-tree",
                    "-z",
                    main_sha,
                    "--",
                    f"data/results/{prof}/{sid}/{crun}/run.yaml",
                ],
                capture_output=True,
                check=False,
            )
            if committed_probe.returncode != 0:
                print(
                    f"ERROR: git ls-tree failed while checking {main_sha[:12]} before disqualifying {raw_target}",
                    file=sys.stderr,
                )
                return 1
            if bool(committed_probe.stdout):
                print(
                    f"ERROR: refusing to disqualify already-committed historical candidate run {raw_target} on main",
                    file=sys.stderr,
                )
                return 1
        ledger_path = data_root / prof / sid / PREMEASUREMENT_LEDGER_FILENAME
        try:
            checker.reject_symlinks_along_path(ledger_path, stop_at=abs_root)
            raw_ledger_txt = read_nofollow_file_under_root(abs_root, ledger_path)
        except FileNotFoundError:
            print(f"ERROR: missing pairing ledger {ledger_path}", file=sys.stderr)
            return 1
        except (ValueError, OSError, UnicodeDecodeError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        rows = [
            json.loads(line)
            for line in raw_ledger_txt.splitlines()
            if line.strip()
        ]
        comp_matches = [
            r
            for r in rows
            if isinstance(r, dict)
            and r.get("phase") == "completed"
            and r.get("candidate_run") == crun
        ]
        if len(comp_matches) != 1:
            print(
                f"ERROR: expected 1 completed pairing entry for {crun!r} in {ledger_path}, found {len(comp_matches)}",
                file=sys.stderr,
            )
            return 1
        comp_entry = comp_matches[0]
        raw_iid = comp_entry.get("intent_id")
        ledger_cand_commit = comp_entry.get("candidate_commit")
        ledger_bin_sha = comp_entry.get("binary_sha256")
        if (
            not isinstance(raw_iid, str)
            or not raw_iid
            or raw_iid != raw_iid.strip()
            or any(ch.isspace() for ch in raw_iid)
            or not isinstance(ledger_cand_commit, str)
            or not re.fullmatch(r"[0-9a-f]{40}", ledger_cand_commit)
            or not isinstance(ledger_bin_sha, str)
            or not re.fullmatch(r"[0-9a-f]{64}", ledger_bin_sha)
        ):
            print(
                f"ERROR: malformed completed pairing entry for {crun!r} in {ledger_path} "
                "(requires whitespace-free intent_id, 40-hex candidate_commit, and 64-hex binary_sha256)",
                file=sys.stderr,
            )
            return 1
        iid = raw_iid
        already_disq = [
            r
            for r in rows
            if isinstance(r, dict)
            and r.get("phase") == "disqualified"
            and r.get("intent_id") == iid
        ]
        if already_disq and pinned_target_di is None:
            had_pending = _has_quarantine_entries_for_pair(
                abs_root, raw_target.parent, (crun, iid)
            )
            if not sweep_disqualify_quarantine_under_root(
                abs_root,
                scope_dir=raw_target.parent,
                confirmed_only=True,
                require_confirmed_pair=(crun, iid),
                already_holding_publish_lock=True,
            ):
                print(
                    f"ERROR: failed to sync {ledger_path} or clean quarantine for {crun!r}",
                    file=sys.stderr,
                )
                return 1
            if had_pending:
                print(
                    f"completed quarantine cleanup for disqualified candidate run {crun} (intent_id={iid})"
                )
                return 0
            print(
                f"ERROR: candidate run {crun!r} (intent_id={iid}) is already disqualified",
                file=sys.stderr,
            )
            return 1
        if pinned_target_di is not None and target_manifest_text is not None:
            t_manifest = yaml.safe_load(target_manifest_text)
            t_lib = t_manifest.get("library") if isinstance(t_manifest, dict) else None
            t_bin = t_manifest.get("binary") if isinstance(t_manifest, dict) else None
            if (
                not isinstance(t_manifest, dict)
                or not isinstance(t_lib, dict)
                or t_lib.get("commit") != ledger_cand_commit
                or not isinstance(t_bin, dict)
                or t_bin.get("sha256") != ledger_bin_sha
            ):
                print(
                    f"ERROR: {raw_target}/run.yaml does not match completed pairing entry for {crun!r}; "
                    "refusing to delete mismatched directory",
                    file=sys.stderr,
                )
                return 1
            moved_ok, _ = quarantine_run_dir_under_root(
                abs_root,
                raw_target,
                expected_dev_ino=pinned_target_di,
                intent_id=iid,
            )
            if not moved_ok:
                print(
                    f"ERROR: refusing to remove {raw_target} across symbolic link or swapped directory inode",
                    file=sys.stderr,
                )
                return 1
            if already_disq:
                if not sweep_disqualify_quarantine_under_root(
                    abs_root,
                    scope_dir=raw_target.parent,
                    confirmed_only=True,
                    require_confirmed_pair=(crun, iid),
                    already_holding_publish_lock=True,
                ):
                    print(
                        f"ERROR: failed to sync {ledger_path} or remove quarantined directory for {crun}",
                        file=sys.stderr,
                    )
                    return 1
                print(
                    f"removed leftover directory for already-disqualified candidate run {crun} (intent_id={iid})"
                )
                return 0
        else:
            try:
                s_dfd = open_nofollow_dir_under_root(abs_root, raw_target.parent)
                try:
                    try:
                        os.stat(crun, dir_fd=s_dfd, follow_symlinks=False)
                        still_exists = True
                    except FileNotFoundError:
                        still_exists = False
                finally:
                    os.close(s_dfd)
            except OSError as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1
            if still_exists:
                print(
                    f"ERROR: candidate run directory {raw_target} appeared concurrently during disqualification; refusing delete",
                    file=sys.stderr,
                )
                return 1
        try:
            append_premeasurement_ledger_row(
                ledger_path,
                {
                    "intent_id": iid,
                    "phase": "disqualified",
                    "disqualified_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "candidate_run": crun,
                    "reason": clean_reason,
                },
                root=abs_root,
                already_holding_publish_lock=True,
            )
        except AmbiguousLedgerAppendError as exc:
            sweep_disqualify_quarantine_under_root(
                abs_root,
                scope_dir=raw_target.parent,
                confirmed_only=True,
                require_confirmed_pair=(crun, iid),
                already_holding_publish_lock=True,
            )
            print(
                f"ERROR: disqualified ledger persistence for {crun} in {ledger_path} is ambiguous ({exc}); "
                f"inspect {ledger_path} and re-run --disqualify-run to confirm cleanup",
                file=sys.stderr,
            )
            return 1
        except OSError as exc:
            print(
                f"ERROR: refusing ledger write across symbolic link or invalid path {ledger_path}: {exc}",
                file=sys.stderr,
            )
            return 1
        if not sweep_disqualify_quarantine_under_root(
            abs_root,
            scope_dir=raw_target.parent,
            confirmed_only=True,
            require_confirmed_pair=(crun, iid),
            already_holding_publish_lock=True,
        ):
            print(
                f"ERROR: appended disqualified entry to {ledger_path}, but quarantine cleanup could not confirm sync/inode for {crun}",
                file=sys.stderr,
            )
            return 1
        print(f"disqualified candidate run {crun} (intent_id={iid}) in {ledger_path}")
        return 0
    finally:
        if pinned_tdfd is not None:
            try:
                fcntl.flock(pinned_tdfd, fcntl.LOCK_UN)
            finally:
                os.close(pinned_tdfd)
        if pub_lock_fd is not None:
            try:
                fcntl.flock(pub_lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(pub_lock_fd)
        release_per_run_gate_lock(gate_lock_fd)


def extract_disqualify_args(argv: list[str]) -> tuple[str | None, str, list[str]]:
    disq_target: str | None = None
    reason = "gate_or_noise_disqualified"
    rest: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--disqualify-run":
            if i + 1 >= len(argv):
                sys.exit("ERROR: --disqualify-run requires <run-dir>")
            disq_target = argv[i + 1]
            i += 2
        elif tok.startswith("--disqualify-run="):
            disq_target = tok.split("=", 1)[1]
            i += 1
        elif tok == "--reason":
            if i + 1 >= len(argv):
                sys.exit("ERROR: --reason requires <text>")
            reason = argv[i + 1]
            i += 2
        elif tok.startswith("--reason="):
            reason = tok.split("=", 1)[1]
            i += 1
        else:
            rest.append(tok)
            i += 1
    return disq_target, reason, rest


def resolve_authoritative_t0_sha(
    abs_root: pathlib.Path,
    checker,
    gates_yaml: pathlib.Path,
    *,
    caller_t0_sha: str | None = None,
) -> str:
    resolved_gates = gates_yaml.resolve()
    if resolved_gates.is_relative_to(abs_root):
        wt_raw = read_nofollow_file_under_root(abs_root, resolved_gates)
    else:
        wt_raw = checker._read_regular_utf8_nofollow(resolved_gates)
    wt_cfg = yaml.safe_load(wt_raw)
    wt_t0_sha, _, _ = checker.validate_gates_config(wt_cfg, gates_yaml)
    if (abs_root / ".git").exists():
        trusted_ref = checker.resolve_trusted_main_ref(abs_root)
        trusted_cfg, trusted_src = checker.load_gates_config_dict(
            gates_yaml, abs_root, trusted_gates_ref=trusted_ref
        )
        trusted_t0_sha, _, _ = checker.validate_gates_config(trusted_cfg, trusted_src)
        if wt_t0_sha != trusted_t0_sha:
            raise ValueError(
                f"working-tree {gates_yaml} baseline_commit={wt_t0_sha} differs from "
                f"trusted main baseline_commit={trusted_t0_sha}; refusing to record run"
            )
        if caller_t0_sha is not None and caller_t0_sha != trusted_t0_sha:
            raise ValueError(
                f"caller t0_sha={caller_t0_sha} differs from trusted main "
                f"baseline_commit={trusted_t0_sha}; refusing to record run"
            )
        return trusted_t0_sha
    if caller_t0_sha is not None and caller_t0_sha != wt_t0_sha:
        raise ValueError(
            f"caller t0_sha={caller_t0_sha} differs from {gates_yaml} baseline_commit={wt_t0_sha}"
        )
    return wt_t0_sha


def _lstat_reg_dev_ino_or_none(path: pathlib.Path) -> tuple[int, int] | None:
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return int(st.st_dev), int(st.st_ino)


def handle_post_measurement_gates_and_check(
    *,
    root: pathlib.Path,
    run_dir: pathlib.Path,
    rec_suite_id: str,
    binary_path: str,
    gates_yaml: pathlib.Path,
    recorded_commit: str,
    t0_sha: str,
    recorder: object,
    discard_and_disqualify_candidate: object,
) -> int | None:
    abs_root = root.resolve()
    gates_cmd = [
        sys.executable,
        str(root / "scripts" / "record_gates.py"),
        rec_suite_id,
        "--binary",
        binary_path,
        "--run-dir",
        str(run_dir),
    ]
    gr = subprocess.run(gates_cmd)
    # A record_gates.py failure disqualifies even when transient (e.g. ENOSPC): a retry on this run
    # could hide guard evidence (e.g. busy-after-run) from the failed attempt.
    if gr.returncode != 0:
        gfd = acquire_per_run_gate_lock_blocking(abs_root, run_dir)
        try:
            recovered_committed_gates = False
            unrecovered_wal = False
            try:
                recorder.recover_uncommitted_gate_txn(run_dir)  # type: ignore[attr-defined]
            except (SystemExit, OSError):
                unrecovered_wal = True
            if unrecovered_wal or os.path.lexists(run_dir / ".record_gates.txn"):
                print(
                    f"ERROR: record_gates.py exited {gr.returncode} and left an unrecovered gate WAL in "
                    f"{run_dir}; preserving {run_dir} on disk for inspection",
                    file=sys.stderr,
                )
                return gr.returncode if gr.returncode > 0 else 1
            if os.path.lexists(run_dir / "gates.json"):
                recovered_committed_gates = True
            if not recovered_committed_gates:
                if gr.returncode < 0 or gr.returncode in (130, 143):
                    print(
                        f"ERROR: record_gates.py interrupted (exit {gr.returncode}) before gate commit; "
                        f"preserving {run_dir} on disk",
                        file=sys.stderr,
                    )
                    return gr.returncode if gr.returncode > 0 else 1
                # Hold gfd continuously across uncommitted verification and quarantine so no
                # concurrent record_gates.py --run-dir can commit gates.json before quarantine!
                discard_and_disqualify_candidate(  # type: ignore[operator]
                    f"record_gates_exit_{gr.returncode}",
                    held_gate_lock_fd=gfd,
                    require_no_gates_json=True,
                )
                return gr.returncode
        finally:
            release_per_run_gate_lock(gfd)
        print(
            f"NOTE: finalized committed gate WAL in {run_dir} after record_gates.py exit {gr.returncode}; "
            "proceeding to T0 gate check",
            file=sys.stderr,
        )

    checked_gates_di = _lstat_reg_dev_ino_or_none(run_dir / "gates.json")
    gate_check_cmd = [
        sys.executable,
        str(root / "scripts" / "check_t0_gates.py"),
        "--gates",
        str(gates_yaml),
        "--baseline-run" if recorded_commit == t0_sha else "--candidate-run",
        str(run_dir),
    ]
    sr = subprocess.run(gate_check_cmd, capture_output=True, text=True)
    if sr.stdout:
        sys.stdout.write(sr.stdout)
        sys.stdout.flush()
    if sr.stderr:
        sys.stderr.write(sr.stderr)
        sys.stderr.flush()
    if sr.returncode != 0:
        # The checker prints its verdict as the final stderr line; quoted text elsewhere must not count.
        sr_err_lines = [ln.strip() for ln in (sr.stderr or "").splitlines() if ln.strip()]
        is_confirmed_verdict = bool(sr_err_lines) and (
            (sr.returncode == 1 and sr_err_lines[-1] == "VERDICT: FAIL")
            or (sr.returncode == 2 and sr_err_lines[-1] == "VERDICT: INCONCLUSIVE")
        )
        if is_confirmed_verdict:
            gfd_chk = acquire_per_run_gate_lock_blocking(abs_root, run_dir)
            try:
                cur_gates_di = _lstat_reg_dev_ino_or_none(run_dir / "gates.json")
                if (
                    os.path.lexists(run_dir / ".record_gates.txn")
                    or checked_gates_di is None
                    or cur_gates_di != checked_gates_di
                ):
                    print(
                        f"ERROR: gate state in {run_dir} changed concurrently during check_t0_gates.py; "
                        f"preserving {run_dir} on disk for inspection",
                        file=sys.stderr,
                    )
                    return sr.returncode
                discard_and_disqualify_candidate(  # type: ignore[operator]
                    f"check_t0_gates_exit_{sr.returncode}",
                    held_gate_lock_fd=gfd_chk,
                )
                return sr.returncode
            finally:
                release_per_run_gate_lock(gfd_chk)
        print(
            f"ERROR: check_t0_gates.py execution error or interruption (exit {sr.returncode}); "
            f"preserving {run_dir} on disk",
            file=sys.stderr,
        )
        return sr.returncode if sr.returncode > 0 else 1
    return None


def main(argv: list[str] | None = None) -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    raw_args = list(sys.argv[1:] if argv is None else argv)
    invoked_prog = sys.argv[0] if argv is None else "scripts/record_run.py"
    invoked_user_argv = [invoked_prog, *raw_args]
    disq_target, disq_reason, raw_args = extract_disqualify_args(raw_args)
    if disq_target is not None:
        if raw_args:
            print(
                f"ERROR: --disqualify-run cannot be combined with recording arguments {raw_args}",
                file=sys.stderr,
            )
            return 1
        checker = load_script_module(root, "check_t0_gates")
        return disqualify_recorded_candidate_run(root, checker, disq_target, disq_reason)

    explicit_t0, forwarded_args = extract_t0_baseline_arg(raw_args)
    if any(a in ("-h", "--help") for a in forwarded_args):
        return int(toolkit_record_main(forwarded_args, root=root) or 0)

    checker = load_script_module(root, "check_t0_gates")
    recorder = load_script_module(root, "record_gates")
    gates_yaml = root / "benchmarks" / "t0-gates.yaml"
    try:
        t0_sha = resolve_authoritative_t0_sha(root.resolve(), checker, gates_yaml)
    except (ValueError, OSError, UnicodeDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    params = parse_candidate_run_params(root, forwarded_args)
    try:
        validate_run_label(params.label)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    profile, suite_id, checkout_dir = params.profile, params.suite_id, pathlib.Path(params.checkout)
    try:
        gates_cfg = yaml.safe_load(checker._read_regular_utf8_nofollow(gates_yaml)) or {}
        min_sets = checker.set_median_min_sets(
            gates_cfg.get("noise_disqualification") or {}, {"suite_id": suite_id}
        )
    except (OSError, UnicodeDecodeError, ValueError, yaml.YAMLError) as exc:
        print(f"ERROR: invalid or unreadable {gates_yaml}: {exc}", file=sys.stderr)
        return 1
    if min_sets is not None and params.aa < min_sets:
        print(
            f"ERROR: {suite_id} needs --aa {min_sets} or more (set_median_suites in {gates_yaml.name}); "
            f"got --aa {params.aa}",
            file=sys.stderr,
        )
        return 1
    all_cpus = list_online_cpu_ids()
    all_policies_before = recorder.collect_measured_cpu_policies(all_cpus)

    wrapper_lock_fd = acquire_wrapper_lock(root)
    if wrapper_lock_fd is None:
        print(
            "ERROR: another scripts/record_run.py measurement holds target/record_run_wrapper.lock",
            file=sys.stderr,
        )
        return 1

    try:
        if not probe_toolkit_campaign_lock_free(root):
            print(
                "ERROR: another campaign run holds target/campaign.lock; the campaign is one measurement at a time",
                file=sys.stderr,
            )
            return 1
        return _run_locked_measurement(
            root=root,
            checker=checker,
            recorder=recorder,
            gates_yaml=gates_yaml,
            t0_sha=t0_sha,
            params=params,
            profile=profile,
            suite_id=suite_id,
            checkout_dir=checkout_dir,
            explicit_t0=explicit_t0,
            forwarded_args=forwarded_args,
            all_policies_before=all_policies_before,
            invoked_user_argv=invoked_user_argv,
        )
    finally:
        release_wrapper_lock(wrapper_lock_fd)


def _run_locked_measurement(
    *,
    root: pathlib.Path,
    checker,
    recorder,
    gates_yaml: pathlib.Path,
    t0_sha: str,
    params,
    profile: str,
    suite_id: str,
    checkout_dir: pathlib.Path,
    explicit_t0: str | None,
    forwarded_args: list[str],
    all_policies_before: dict[str, dict[str, str]],
    invoked_user_argv: list[str] | None = None,
) -> int:
    try:
        validate_run_label(getattr(params, "label", None))
        abs_root = root.resolve()
        for protected_sub in (
            abs_root / "benchmarks",
            abs_root / "data",
            abs_root / "result",
        ):
            checker.reject_symlinks_in_subtree(protected_sub, stop_at=abs_root)
        checker.reject_symlinks_along_path(
            abs_root / "data" / "results" / (profile or "_") / (suite_id or "_"),
            stop_at=abs_root,
        )
        t0_sha = resolve_authoritative_t0_sha(
            abs_root, checker, gates_yaml, caller_t0_sha=t0_sha
        )
    except (ValueError, OSError, UnicodeDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    paired_t0: tuple[pathlib.Path, str, str | None] | None = None
    intent_id: str | None = None
    ledger_path: pathlib.Path | None = None
    target_commit = ""
    if profile and suite_id and (checkout_dir / ".git").exists():
        rev = subprocess.run(
            ["git", "-C", str(checkout_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        target_commit = rev.stdout.strip() if rev.returncode == 0 else ""
        if target_commit and target_commit != t0_sha:
            paired_t0 = select_premeasurement_t0_baseline(
                root,
                checker,
                recorder,
                profile,
                suite_id,
                t0_sha,
                explicit_t0,
                all_policies_before,
                candidate_args=forwarded_args,
            )
            t0_dir, pre_t0_sha, pre_reg_commit = paired_t0
            intent_id = uuid.uuid4().hex
            ledger_path = (
                root / "data" / "results" / profile / suite_id / PREMEASUREMENT_LEDGER_FILENAME
            )
            started_row: dict[str, object] = {
                "intent_id": intent_id,
                "phase": "started",
                "recorded_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "candidate_commit": target_commit,
                "t0_run": t0_dir.resolve().name,
                "t0_evidence_sha256": pre_t0_sha,
                "reps": int(params.reps),
                "aa": int(params.aa),
                "prime_ms": int(params.prime_ms),
            }
            if pre_reg_commit is not None:
                started_row["t0_registration_commit"] = pre_reg_commit
            try:
                append_premeasurement_ledger_row(ledger_path, started_row, root=root)
            except OSError as exc:
                print(
                    f"ERROR: refusing pre-measurement ledger write across symbolic link or invalid path "
                    f"{ledger_path}: {exc}",
                    file=sys.stderr,
                )
                return 1

    caller_no_publish = "--no-publish" in forwarded_args
    record_args = forwarded_args if caller_no_publish else [*forwarded_args, "--no-publish"]
    inv_build_nonce = uuid.uuid4().hex
    data_results_root = (root / "data" / "results").resolve()

    eff_user_argv = (
        list(invoked_user_argv)
        if invoked_user_argv is not None
        else ["scripts/record_run.py", *forwarded_args]
    )
    child_env = dict(os.environ)
    child_env["PBENCH_BUILD_NONCE"] = inv_build_nonce
    child_env["PBENCH_RECORD_USER_ARGV_JSON"] = json.dumps(eff_user_argv)
    if paired_t0 is not None:
        child_env["PBENCH_PAIRED_T0_RUN"] = paired_t0[0].resolve().name
        child_env["PBENCH_PAIRED_T0_SHA256"] = paired_t0[1]
        if paired_t0[2] is not None:
            child_env["PBENCH_PAIRED_T0_REG_COMMIT"] = paired_t0[2]
        else:
            child_env.pop("PBENCH_PAIRED_T0_REG_COMMIT", None)
    else:
        child_env.pop("PBENCH_PAIRED_T0_RUN", None)
        child_env.pop("PBENCH_PAIRED_T0_SHA256", None)
        child_env.pop("PBENCH_PAIRED_T0_REG_COMMIT", None)

    with tempfile.TemporaryDirectory(prefix="pbench-record-marker-") as marker_tmp:
        marker_file = pathlib.Path(marker_tmp) / "created_run_dirs.txt"
        marker_file.write_text("", encoding="utf-8")

        def read_owned_created_dirs() -> list[tuple[int, int, pathlib.Path]]:
            if not marker_file.is_file():
                return []
            owned: list[tuple[int, int, pathlib.Path]] = []
            seen: set[tuple[int, int, pathlib.Path]] = set()
            for raw_line in marker_file.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split(" ", 2)
                if len(parts) != 3 or not parts[0].isdigit() or not parts[1].isdigit():
                    continue
                cpath = pathlib.Path(os.path.abspath(parts[2]))
                try:
                    rel = cpath.relative_to(data_results_root)
                except ValueError:
                    continue
                if len(rel.parts) != 3:
                    continue
                key = (int(parts[0]), int(parts[1]), cpath)
                if key not in seen:
                    seen.add(key)
                    owned.append(key)
            return owned

        def cleanup_failed_recording() -> None:
            # Child subprocess has already terminated and released its target/campaign.lock fd.
            # Acquire target/campaign.lock and remove ONLY directories created by this invocation.
            owned_entries = read_owned_created_dirs()
            if owned_entries:
                camp_lock_path = root / "target" / "campaign.lock"
                camp_lock_path.parent.mkdir(parents=True, exist_ok=True)
                cfd = os.open(str(camp_lock_path), os.O_RDWR | os.O_CREAT, 0o600)
                try:
                    try:
                        fcntl.flock(cfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        have_camp_lock = True
                    except OSError:
                        have_camp_lock = False
                    if have_camp_lock:
                        try:
                            for exp_dev, exp_ino, partial_dir in owned_entries:
                                rmtree_nofollow_under_root(
                                    root,
                                    partial_dir,
                                    expected_dev_ino=(exp_dev, exp_ino),
                                )
                        finally:
                            fcntl.flock(cfd, fcntl.LOCK_UN)
                finally:
                    os.close(cfd)
            if intent_id is not None and ledger_path is not None:
                try:
                    append_premeasurement_ledger_row(
                        ledger_path,
                        {
                            "intent_id": intent_id,
                            "phase": "aborted",
                            "aborted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        },
                        root=root,
                    )
                except OSError as exc:
                    print(
                        f"ERROR: refusing aborted ledger write across symbolic link or invalid path "
                        f"{ledger_path}: {exc}",
                        file=sys.stderr,
                    )

        child_proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _TOOLKIT_CHILD_RUNNER,
                str(root),
                str(marker_file),
                *record_args,
            ],
            env=child_env,
        )
        try:
            rc = int(child_proc.wait())
        except BaseException:
            if child_proc.poll() is None:
                try:
                    child_proc.terminate()
                    child_proc.wait(timeout=10)
                except Exception:  # noqa: BLE001
                    child_proc.kill()
                    child_proc.wait()
            cleanup_failed_recording()
            raise

        if rc != 0:
            cleanup_failed_recording()
            return rc

        created: list[tuple[pathlib.Path, tuple[int, int], dict]] = []
        for exp_dev, exp_ino, cdir in read_owned_created_dirs():
            try:
                raw_manifest_txt = read_nofollow_file_under_root(
                    root,
                    cdir / "run.yaml",
                    expected_parent_dev_ino=(exp_dev, exp_ino),
                )
            except (OSError, UnicodeDecodeError):
                continue
            loaded_m = yaml.safe_load(raw_manifest_txt)
            if isinstance(loaded_m, dict):
                # Keep the unresolved cdir path under root so every subsequent sidecar write
                # and cleanup traverses from root with O_NOFOLLOW + expected_parent_dev_ino!
                created.append((cdir, (exp_dev, exp_ino), loaded_m))
        if len(created) != 1:
            cleanup_failed_recording()
            print(
                f"ERROR: expected 1 new run directory created by this invocation, observed {len(created)}",
                file=sys.stderr,
            )
            return 1

    run_dir, run_dir_dev_ino, manifest = created[0]
    raw_sets = (manifest.get("threads") or {}).get("cpu_sets") or {}
    if isinstance(raw_sets, dict) and raw_sets:
        measured_cpus = sorted(
            {c for spec in raw_sets.values() for c in recorder.parse_cpu_list(str(spec))}
        )
        before_measured = {str(c): all_policies_before.get(str(c), {}) for c in measured_cpus}
        after_measured = recorder.collect_measured_cpu_policies(measured_cpus)
        try:
            recorder.validate_required_cpu_policies(
                "live pre-run", before_measured, measured_cpus
            )
            recorder.validate_required_cpu_policies(
                "live post-run", after_measured, measured_cpus
            )
        except SystemExit:
            rmtree_nofollow_under_root(
                root, run_dir, expected_dev_ino=run_dir_dev_ino
            )
            if intent_id is not None and ledger_path is not None:
                try:
                    append_premeasurement_ledger_row(
                        ledger_path,
                        {
                            "intent_id": intent_id,
                            "phase": "aborted",
                            "aborted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        },
                        root=root,
                    )
                except OSError:
                    pass
            raise
        if after_measured != before_measured:
            rmtree_nofollow_under_root(
                root, run_dir, expected_dev_ino=run_dir_dev_ino
            )
            if intent_id is not None and ledger_path is not None:
                try:
                    append_premeasurement_ledger_row(
                        ledger_path,
                        {
                            "intent_id": intent_id,
                            "phase": "aborted",
                            "aborted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        },
                        root=root,
                    )
                except OSError:
                    pass
            print(
                f"ERROR: measured CPU frequency policy changed during timed run (discarded {run_dir}): "
                f"before={before_measured!r} vs after={after_measured!r}",
                file=sys.stderr,
            )
            return 1
        try:
            write_nofollow_file_under_root(
                root,
                run_dir / "cpu-policies.json",
                json.dumps(after_measured, indent=2, sort_keys=True) + "\n",
                expected_parent_dev_ino=run_dir_dev_ino,
            )
        except OSError as exc:
            rmtree_nofollow_under_root(
                root, run_dir, expected_dev_ino=run_dir_dev_ino
            )
            print(
                f"ERROR: refusing cpu-policies.json write across symbolic link or swapped run dir: {exc}",
                file=sys.stderr,
            )
            return 1

    recorded_commit = str((manifest.get("library") or {}).get("commit") or "")
    if not re.fullmatch(r"[0-9a-f]{40}", recorded_commit) or (
        target_commit and recorded_commit != target_commit
    ):
        rmtree_nofollow_under_root(
            root, run_dir, expected_dev_ino=run_dir_dev_ino
        )
        if intent_id is not None and ledger_path is not None:
            try:
                append_premeasurement_ledger_row(
                    ledger_path,
                    {
                        "intent_id": intent_id,
                        "phase": "aborted",
                        "aborted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    },
                    root=root,
                )
            except OSError:
                pass
        print(
            f"ERROR: recorded run.yaml library.commit={recorded_commit!r} is invalid or does not match "
            f"pre-measurement checkout HEAD {target_commit!r} (discarded {run_dir})",
            file=sys.stderr,
        )
        return 1
    if recorded_commit != t0_sha:
        if paired_t0 is None or intent_id is None or ledger_path is None:
            rmtree_nofollow_under_root(
                root, run_dir, expected_dev_ino=run_dir_dev_ino
            )
            print(
                f"ERROR: non-T0 candidate {recorded_commit} lacked a pre-measurement T0 baseline "
                f"(discarded {run_dir})",
                file=sys.stderr,
            )
            return 1
        t0_dir, pre_t0_sha, pre_reg_commit = paired_t0
        post_t0_sha = checker.compute_t0_evidence_sha256(t0_dir)
        if post_t0_sha != pre_t0_sha:
            rmtree_nofollow_under_root(
                root, run_dir, expected_dev_ino=run_dir_dev_ino
            )
            try:
                append_premeasurement_ledger_row(
                    ledger_path,
                    {
                        "intent_id": intent_id,
                        "phase": "aborted",
                        "aborted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    },
                    root=root,
                )
            except OSError:
                pass
            print(
                f"ERROR: paired T0 baseline {t0_dir} evidence mutated during candidate timing "
                f"({pre_t0_sha} -> {post_t0_sha}); discarded {run_dir}",
                file=sys.stderr,
            )
            return 1
        try:
            write_nofollow_file_under_root(
                root,
                run_dir / "t0_baseline.txt",
                checker.format_t0_baseline_pin(
                    t0_dir,
                    pre_reg_commit,
                    precomputed_evidence_sha256=pre_t0_sha,
                ),
                expected_parent_dev_ino=run_dir_dev_ino,
            )
        except OSError as exc:
            rmtree_nofollow_under_root(
                root, run_dir, expected_dev_ino=run_dir_dev_ino
            )
            print(
                f"ERROR: refusing t0_baseline.txt write across symbolic link or swapped run dir: {exc}",
                file=sys.stderr,
            )
            return 1
        completed_row: dict[str, object] = {
            "intent_id": intent_id,
            "phase": "completed",
            "completed_at": str(manifest.get("timestamp") or ""),
            "candidate_run": run_dir.name,
            "candidate_commit": recorded_commit,
            "binary_sha256": str((manifest.get("binary") or {}).get("sha256") or ""),
            "t0_run": t0_dir.resolve().name,
            "t0_evidence_sha256": pre_t0_sha,
        }
        if pre_reg_commit is not None:
            completed_row["t0_registration_commit"] = pre_reg_commit
        try:
            append_premeasurement_ledger_row(ledger_path, completed_row, root=root)
        except AmbiguousLedgerAppendError as exc:
            print(
                f"ERROR: completed ledger persistence for {run_dir} in {ledger_path} is ambiguous ({exc}); "
                f"preserving {run_dir} on disk (inspect {ledger_path} or run --disqualify-run if rejected)",
                file=sys.stderr,
            )
            return 1
        except OSError as exc:
            rmtree_nofollow_under_root(
                root, run_dir, expected_dev_ino=run_dir_dev_ino
            )
            print(
                f"ERROR: refusing completed ledger write across symbolic link or invalid path {ledger_path}: {exc}",
                file=sys.stderr,
            )
            return 1

    # Before the --no-publish return, so the manual flow's check_t0_gates.py finds the file too.
    try:
        checker.write_set_medians(run_dir, root, gates_yaml)
    except (OSError, UnicodeDecodeError, ValueError, yaml.YAMLError) as exc:
        # check_t0_gates.py reports the missing file or the invalid run as FAIL.
        print(f"WARNING: could not write {run_dir / checker.SET_MEDIANS_FILE}: {exc}", file=sys.stderr)

    if caller_no_publish:
        return 0

    rec_suite_id = str(manifest["suite_id"])
    binary_path = str((manifest.get("binary") or {}).get("path") or "")

    def discard_and_disqualify_candidate(
        failure_reason: str,
        *,
        held_gate_lock_fd: int | None = None,
        require_no_gates_json: bool = False,
    ) -> None:
        if recorded_commit != t0_sha and intent_id is not None and ledger_path is not None:
            abs_root = root.resolve()
            gfd = (
                held_gate_lock_fd
                if held_gate_lock_fd is not None
                else acquire_per_run_gate_lock_blocking(abs_root, run_dir)
            )
            pub_lfd: int | None = None
            try:
                if os.path.lexists(run_dir / ".record_gates.txn") or (
                    require_no_gates_json and os.path.lexists(run_dir / "gates.json")
                ):
                    print(
                        f"ERROR: refusing automatic candidate cleanup for {run_dir}: "
                        "gate artifacts or WAL appeared concurrently",
                        file=sys.stderr,
                    )
                    return
                try:
                    pub_lfd = _acquire_publish_report_lock_blocking(abs_root, checker)
                    raw_target_abs = pathlib.Path(os.path.abspath(str(run_dir)))
                    try:
                        rel_parts = raw_target_abs.relative_to(
                            abs_root / "data" / "results"
                        ).parts
                        want_rel = (
                            f"data/results/{rel_parts[0]}/{rel_parts[1]}/{rel_parts[2]}"
                            if len(rel_parts) == 3
                            else ""
                        )
                    except ValueError:
                        want_rel = ""
                    ref_md = _find_referencing_published_page(
                        abs_root, checker, raw_target_abs, want_rel
                    )
                except (ValueError, OSError, UnicodeDecodeError) as exc:
                    print(
                        f"ERROR: refusing automatic candidate cleanup for {run_dir} ({exc})",
                        file=sys.stderr,
                    )
                    return
                if ref_md is not None:
                    print(
                        f"ERROR: refusing automatic candidate cleanup for {run_dir}: "
                        f"referenced by published result page {ref_md}",
                        file=sys.stderr,
                    )
                    return
                moved_ok, _ = quarantine_run_dir_under_root(
                    abs_root,
                    run_dir,
                    expected_dev_ino=run_dir_dev_ino,
                    intent_id=intent_id,
                )
                if moved_ok:
                    try:
                        append_premeasurement_ledger_row(
                            ledger_path,
                            {
                                "intent_id": intent_id,
                                "phase": "disqualified",
                                "disqualified_at": datetime.datetime.now(
                                    datetime.timezone.utc
                                ).isoformat(),
                                "candidate_run": run_dir.name,
                                "reason": failure_reason,
                            },
                            root=abs_root,
                            already_holding_publish_lock=True,
                        )
                    except AmbiguousLedgerAppendError as exc:
                        sweep_disqualify_quarantine_under_root(
                            abs_root,
                            scope_dir=run_dir.parent,
                            confirmed_only=True,
                            require_confirmed_pair=(run_dir.name, intent_id),
                            already_holding_publish_lock=True,
                        )
                        print(
                            f"ERROR: disqualified ledger persistence for {run_dir} in {ledger_path} is ambiguous ({exc}); "
                            f"inspect {ledger_path} and resume with: "
                            f"python3 scripts/record_run.py --disqualify-run {run_dir} --reason {failure_reason}",
                            file=sys.stderr,
                        )
                    except OSError as exc:
                        print(
                            f"ERROR: quarantined rejected candidate directory {run_dir}, but failed to append "
                            f"disqualified entry to {ledger_path} ({exc}); resume with: "
                            f"python3 scripts/record_run.py --disqualify-run {run_dir} --reason {failure_reason}",
                            file=sys.stderr,
                        )
                    else:
                        if not sweep_disqualify_quarantine_under_root(
                            abs_root,
                            scope_dir=run_dir.parent,
                            confirmed_only=True,
                            require_confirmed_pair=(run_dir.name, intent_id),
                            already_holding_publish_lock=True,
                        ):
                            print(
                                f"ERROR: appended disqualified entry for {run_dir}, but quarantine cleanup could not confirm sync/inode; "
                                f"resume cleanup with: python3 scripts/record_run.py --disqualify-run {run_dir} --reason {failure_reason}",
                                file=sys.stderr,
                            )
                else:
                    print(
                        f"ERROR: failed to quarantine rejected candidate directory {run_dir}; resume with: "
                        f"python3 scripts/record_run.py --disqualify-run {run_dir} --reason {failure_reason}",
                        file=sys.stderr,
                    )
            finally:
                if pub_lfd is not None:
                    try:
                        fcntl.flock(pub_lfd, fcntl.LOCK_UN)
                    finally:
                        os.close(pub_lfd)
                if held_gate_lock_fd is None:
                    release_per_run_gate_lock(gfd)

    if not binary_path:
        discard_and_disqualify_candidate("missing_binary_path")
        print(f"ERROR: recorded {run_dir}/run.yaml lacks binary.path", file=sys.stderr)
        return 1

    post_gate_rc = handle_post_measurement_gates_and_check(
        root=root,
        run_dir=run_dir,
        rec_suite_id=rec_suite_id,
        binary_path=binary_path,
        gates_yaml=gates_yaml,
        recorded_commit=recorded_commit,
        t0_sha=t0_sha,
        recorder=recorder,
        discard_and_disqualify_candidate=discard_and_disqualify_candidate,
    )
    if post_gate_rc is not None:
        return post_gate_rc

    pin_file = root / "pins" / "pencil-rs.rev"
    if recorded_commit == t0_sha:
        try:
            checker.reject_symlinks_along_path(pin_file)
            pin_txt = checker._read_regular_utf8_nofollow(pin_file)
        except FileNotFoundError:
            pin_txt = None
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            print(f"ERROR: unreadable or non-regular {pin_file}: {exc}", file=sys.stderr)
            return 1
        if pin_txt is not None:
            current_pin = rev_file_value(pin_txt).strip().lower()
            if current_pin and current_pin != t0_sha.lower():
                print(
                    f"recorded refreshed T0 baseline {run_dir} without overwriting published result/ pages "
                    f"(pins/pencil-rs.rev={current_pin[:12]} is ahead of T0; run scripts/pin_active_t0.py next)"
                )
                return 0

    # Measurement has already passed check_t0_gates.py above: never delete or disqualify
    # a gate-passing run if report/index rendering below encounters a publication error.
    # publish_report.py updates both the published page and result/{INDEX,HISTORY}.md atomically
    # under target/publish_report.lock.
    pub_cmd = [sys.executable, str(root / "scripts" / "publish_report.py"), str(run_dir)]
    return subprocess.run(pub_cmd).returncode


if __name__ == "__main__":
    sys.exit(main())
