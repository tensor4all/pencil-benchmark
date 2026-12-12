#!/usr/bin/env python3
"""Record deterministic `pbench-launch gates` allocation and peak live-byte metrics for a suite.

Usage:
    python scripts/record_gates.py <suite-id> --binary <path-to-pbench-launch> [--run-dir <dir>] [--out <gates.json>]
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import hashlib
import importlib.util
import json
import os
import pathlib
import platform
import re
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tempfile

import yaml

_F_SETLEASE = getattr(fcntl, "F_SETLEASE", 1024)
_F_SETSIG = getattr(fcntl, "F_SETSIG", 10)


class _PreexistingDestError(FileExistsError):
    def __init__(self, dest: pathlib.Path) -> None:
        super().__init__(f"destination already exists: {dest}")
        self.dest = dest


def write_all_bytes(fd: int, data: bytes, label: pathlib.Path) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError(f"short/zero write while staging {label}")
        view = view[written:]


def fsync_directory(dpath: pathlib.Path) -> None:
    dfd = os.open(str(dpath), os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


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
        and bool(re.fullmatch(rf"\.tmp\.{re.escape(dest_name)}\.[A-Za-z0-9_-]+", tmp_name))
    )


def _stage_temp_file_keep_fd(
    dest: pathlib.Path,
    data: bytes,
    mode: int = 0o644,
    *,
    dir_fd: int,
    on_before_dentry: object = None,
) -> tuple[pathlib.Path, int, int, int]:
    if not os.path.isdir("/proc/self/fd") or not hasattr(os, "O_TMPFILE"):
        raise RuntimeError(
            f"FD-pinned staging for {dest} requires Linux O_TMPFILE and /proc/self/fd"
        )
    fd = os.open(".", os.O_RDWR | os.O_TMPFILE, mode, dir_fd=dir_fd)
    st = os.fstat(fd)
    st_dev, st_ino = int(st.st_dev), int(st.st_ino)
    candidate_unlink_name: str | None = None
    try:
        write_all_bytes(fd, data, dest)
        os.fchmod(fd, mode)
        os.fsync(fd)
        for _ in range(32):
            cand_name = f".tmp.{dest.name}.{secrets.token_hex(8)}"
            if _lstat_dev_ino(dest.parent / cand_name, dir_fd=dir_fd) is None:
                tmp_name = cand_name
                break
        else:
            raise OSError(f"unable to allocate unique staged temp name for {dest}")
        if callable(on_before_dentry):
            on_before_dentry(tmp_name, st_dev, st_ino)
        # Arm candidate_unlink_name BEFORE os.link so an interrupt immediately after
        # os.link completes in the kernel still cleans up tmp_name on unwind!
        candidate_unlink_name = tmp_name
        os.link(
            f"/proc/self/fd/{fd}",
            tmp_name,
            dst_dir_fd=dir_fd,
            follow_symlinks=True,
        )
        return dest.parent / tmp_name, st_dev, st_ino, fd
    except BaseException:
        try:
            if candidate_unlink_name is not None:
                _unlink_owned_path(
                    dest.parent / candidate_unlink_name, (st_dev, st_ino), dir_fd=dir_fd
                )
        finally:
            os.close(fd)
        raise


def _stage_temp_file(
    dest: pathlib.Path,
    data: bytes,
    mode: int = 0o644,
    *,
    create_parent: bool = True,
    dir_fd: int | None = None,
) -> tuple[pathlib.Path, int, int]:
    owned_dfd: int | None = None
    if dir_fd is None:
        if create_parent:
            dest.parent.mkdir(parents=True, exist_ok=True)
        elif not dest.parent.is_dir():
            raise FileNotFoundError(f"parent directory missing for {dest}")
        owned_dfd = os.open(
            str(dest.parent), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        )
        eff_dfd = owned_dfd
    else:
        eff_dfd = dir_fd
    try:
        tmp_path, st_dev, st_ino, fd = _stage_temp_file_keep_fd(
            dest, data, mode, dir_fd=eff_dfd
        )
        os.close(fd)
        return tmp_path, st_dev, st_ino
    finally:
        if owned_dfd is not None:
            os.close(owned_dfd)


def _is_reg_dev_ino(
    path: pathlib.Path, *, dir_fd: int | None = None
) -> tuple[bool, tuple[int, int] | None]:
    try:
        if dir_fd is not None:
            st = os.stat(path.name, dir_fd=dir_fd, follow_symlinks=False)
        else:
            st = os.lstat(path)
    except FileNotFoundError:
        return False, None
    return stat.S_ISREG(st.st_mode), (int(st.st_dev), int(st.st_ino))


def _link_staged_temp_file(
    tmp_path: pathlib.Path,
    dest: pathlib.Path,
    expected_dev_ino: tuple[int, int],
    *,
    dir_fd: int | None = None,
    pinned_src_fd: int | None = None,
) -> None:
    if not os.path.isdir("/proc/self/fd"):
        raise RuntimeError(
            f"FD-pinned atomic link for {dest} requires /proc/self/fd on Linux"
        )
    open_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    owned_dfd: int | None = None
    if dir_fd is None:
        owned_dfd = os.open(
            str(dest.parent), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        )
        eff_dfd = owned_dfd
    else:
        eff_dfd = dir_fd
    owned_vfd: int | None = None
    try:
        is_reg_tmp, cur_tmp_di = _is_reg_dev_ino(tmp_path, dir_fd=eff_dfd)
        if not is_reg_tmp or cur_tmp_di != expected_dev_ino:
            raise RuntimeError(
                f"staged temp file {tmp_path} was replaced or altered before link "
                f"(regular={is_reg_tmp}, inode={cur_tmp_di}, expected={expected_dev_ino})"
            )
        if pinned_src_fd is not None:
            vfd = pinned_src_fd
        else:
            try:
                owned_vfd = os.open(tmp_path.name, open_flags, dir_fd=eff_dfd)
            except OSError as exc:
                raise RuntimeError(
                    f"staged temp file {tmp_path} was replaced or altered before link: {exc}"
                ) from exc
            vfd = owned_vfd
        vst = os.fstat(vfd)
        v_di = (int(vst.st_dev), int(vst.st_ino))
        if not stat.S_ISREG(vst.st_mode) or v_di != expected_dev_ino or vst.st_nlink < 1:
            raise RuntimeError(
                f"staged temp file {tmp_path} was replaced or altered before link "
                f"(regular={stat.S_ISREG(vst.st_mode)}, inode={v_di}, nlink={vst.st_nlink}, expected={expected_dev_ino})"
            )
        try:
            if dir_fd is not None:
                os.link(
                    f"/proc/self/fd/{vfd}",
                    dest.name,
                    dst_dir_fd=dir_fd,
                    follow_symlinks=True,
                )
            else:
                slash_fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.link(
                        f"proc/self/fd/{vfd}",
                        dest,
                        src_dir_fd=slash_fd,
                        follow_symlinks=True,
                    )
                finally:
                    os.close(slash_fd)
        except FileExistsError as exc:
            raise _PreexistingDestError(dest) from exc
        except OSError as exc:
            raise RuntimeError(
                f"FD-pinned link from /proc/self/fd/{vfd} to {dest} failed: {exc}"
            ) from exc
        is_reg_dst, cur_dst_di = _is_reg_dev_ino(dest, dir_fd=dir_fd)
        if not is_reg_dst or cur_dst_di != expected_dev_ino:
            # Never pass cur_dst_di here: only unlink dest if it still points to our expected_dev_ino!
            _unlink_owned_path(dest, expected_dev_ino, dir_fd=dir_fd)
            raise RuntimeError(
                f"linked artifact {dest} failed post-link regular-file/inode check "
                f"(regular={is_reg_dst}, inode={cur_dst_di}, expected={expected_dev_ino})"
            )
    finally:
        try:
            if owned_vfd is not None:
                os.close(owned_vfd)
        finally:
            try:
                _unlink_owned_path(tmp_path, expected_dev_ino, dir_fd=dir_fd)
            finally:
                if owned_dfd is not None:
                    os.close(owned_dfd)


def atomic_link_new_file(
    dest: pathlib.Path,
    data: bytes,
    mode: int = 0o644,
    *,
    create_parent: bool = True,
) -> tuple[int, int]:
    tmp_path, st_dev, st_ino = _stage_temp_file(
        dest, data, mode, create_parent=create_parent
    )
    _link_staged_temp_file(tmp_path, dest, (st_dev, st_ino))
    return st_dev, st_ino


def _lstat_dev_ino(
    path: pathlib.Path, *, dir_fd: int | None = None
) -> tuple[int, int] | None:
    try:
        if dir_fd is not None:
            st = os.stat(path.name, dir_fd=dir_fd, follow_symlinks=False)
        else:
            st = os.lstat(path)
    except FileNotFoundError:
        return None
    return int(st.st_dev), int(st.st_ino)


def _unlink_owned_path(
    path: pathlib.Path,
    expected_dev_ino: tuple[int, int],
    *,
    dir_fd: int | None = None,
) -> bool:
    is_reg, cur = _is_reg_dev_ino(path, dir_fd=dir_fd)
    if cur is None:
        return True
    if not is_reg or cur != expected_dev_ino:
        # File belongs to another writer / symlink / preexisting destination; preserve it.
        return True
    open_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    try:
        if dir_fd is not None:
            ufd = os.open(path.name, open_flags, dir_fd=dir_fd)
        else:
            ufd = os.open(str(path), open_flags)
    except FileNotFoundError:
        return True
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return True
        return False
    try:
        ust = os.fstat(ufd)
        if not stat.S_ISREG(ust.st_mode) or (
            int(ust.st_dev),
            int(ust.st_ino),
        ) != expected_dev_ino:
            return True
        is_reg_now, cur_now = _is_reg_dev_ino(path, dir_fd=dir_fd)
        if cur_now is None:
            return True
        if not is_reg_now or cur_now != expected_dev_ino:
            return True
        try:
            if dir_fd is not None:
                os.unlink(path.name, dir_fd=dir_fd)
            else:
                path.unlink()
        except FileNotFoundError:
            return True
        except OSError:
            return False
        after = _lstat_dev_ino(path, dir_fd=dir_fd)
        return after is None or after != expected_dev_ino
    finally:
        os.close(ufd)


def _open_regular_file_utf8_strict_keep_fd(
    path: pathlib.Path, *, dir_fd: int | None = None
) -> tuple[str, tuple[int, int], int]:
    open_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    if dir_fd is not None:
        fd = os.open(path.name, open_flags, dir_fd=dir_fd)
    else:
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
        txt = b"".join(chunks).decode("utf-8", errors="strict")
        return txt, (int(st.st_dev), int(st.st_ino)), fd
    except BaseException:
        os.close(fd)
        raise


def _open_and_read_regular_file_utf8_strict(
    path: pathlib.Path, *, dir_fd: int | None = None
) -> tuple[str, tuple[int, int]]:
    txt, di, fd = _open_regular_file_utf8_strict_keep_fd(path, dir_fd=dir_fd)
    os.close(fd)
    return txt, di


def _read_regular_file_utf8_strict(
    path: pathlib.Path, *, dir_fd: int | None = None
) -> str:
    txt, _ = _open_and_read_regular_file_utf8_strict(path, dir_fd=dir_fd)
    return txt


def _finalize_recovered_wal_unlink(
    txn_path: pathlib.Path,
    wal_di: tuple[int, int],
    wal_fd: int | None,
    run_dir: pathlib.Path,
    *,
    dir_fd: int | None = None,
) -> None:
    if wal_fd is not None and os.fstat(wal_fd).st_nlink < 1:
        sys.exit(
            f"ERROR: gate WAL {txn_path} was unlinked or replaced concurrently during recovery; refusing to proceed"
        )
    if _is_reg_dev_ino(txn_path, dir_fd=dir_fd) != (True, wal_di):
        sys.exit(
            f"ERROR: gate WAL {txn_path} changed concurrently during recovery; refusing to proceed"
        )
    try:
        if dir_fd is not None:
            os.fsync(dir_fd)
        else:
            fsync_directory(run_dir)
    except OSError as exc:
        sys.exit(
            f"ERROR: failed to fsync recovered directory entries before removing gate WAL {txn_path}: {exc}"
        )
    if not _unlink_owned_path(txn_path, wal_di, dir_fd=dir_fd):
        sys.exit(f"ERROR: failed to remove gate WAL {txn_path}")
    try:
        if dir_fd is not None:
            os.fsync(dir_fd)
        else:
            fsync_directory(run_dir)
    except OSError as exc:
        sys.exit(f"ERROR: failed to fsync directory after removing gate WAL {txn_path}: {exc}")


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


def recover_uncommitted_gate_txn(
    run_dir: pathlib.Path, *, dir_fd: int | None = None
) -> None:
    txn_path = run_dir / ".record_gates.txn"
    owned_lock_dfd: int | None = None
    if dir_fd is None:
        try:
            owned_lock_dfd = os.open(
                str(run_dir), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            )
        except FileNotFoundError:
            return
        except OSError as exc:
            sys.exit(
                f"ERROR: refusing gate WAL recovery on symbolic link or invalid directory {run_dir}: {exc}"
            )
        fcntl.flock(owned_lock_dfd, fcntl.LOCK_EX)
        eff_dir_fd = owned_lock_dfd
    else:
        eff_dir_fd = dir_fd
    wal_fd: int | None = None
    try:
        try:
            raw_text, wal_di, wal_fd = _open_regular_file_utf8_strict_keep_fd(
                txn_path, dir_fd=eff_dir_fd
            )
        except FileNotFoundError:
            return
        except UnicodeDecodeError as exc:
            sys.exit(
                f"ERROR: invalid UTF-8 gate WAL {txn_path} ({exc}); "
                "refusing to unlink files or start a new gate transaction"
            )
        except OSError as exc:
            sys.exit(
                f"ERROR: invalid gate WAL node {txn_path} ({exc}); "
                "refusing to unlink files or start a new gate transaction"
            )
        if os.fstat(wal_fd).st_nlink < 1 or _is_reg_dev_ino(
            txn_path, dir_fd=eff_dir_fd
        ) != (True, wal_di):
            sys.exit(
                f"ERROR: gate WAL {txn_path} changed concurrently during recovery; refusing to proceed"
            )
        try:
            (
                wal_ver,
                tracked,
                saw_commit_footer,
                has_truncated_tail,
            ) = _parse_gate_wal_document(raw_text)
        except ValueError as exc:
            sys.exit(
                f"ERROR: {exc} in {txn_path}; refusing to unlink unverified files"
            )
        if wal_ver is None:
            # Power loss between O_CREAT and completing the WAL header: zero dentries exist.
            _finalize_recovered_wal_unlink(
                txn_path, wal_di, wal_fd, run_dir, dir_fd=eff_dir_fd
            )
            return
        if os.fstat(wal_fd).st_nlink < 1 or _is_reg_dev_ino(
            txn_path, dir_fd=eff_dir_fd
        ) != (True, wal_di):
            sys.exit(
                f"ERROR: gate WAL {txn_path} changed concurrently before artifact recovery; refusing to proceed"
            )
        dest_names = [dest_name for _, dest_name, _ in tracked]
        if wal_ver == "v3" and saw_commit_footer:
            # COMMITTED\n is the durable atomic commit point: NEVER roll back committed outputs!
            if (
                not tracked
                or "gates.json" not in dest_names
                or not all(
                    _is_reg_dev_ino(run_dir / dest_name, dir_fd=eff_dir_fd)
                    == (True, exp_di)
                    for _, dest_name, exp_di in tracked
                )
            ):
                sys.exit(
                    f"ERROR: committed gate WAL {txn_path} does not match on-disk gate artifacts; "
                    "refusing to delete committed evidence"
                )
            tmp_cleanup_ok = True
            for tmp_name, _, exp_di in tracked:
                if not _unlink_owned_path(run_dir / tmp_name, exp_di, dir_fd=eff_dir_fd):
                    tmp_cleanup_ok = False
            if not tmp_cleanup_ok:
                sys.exit(
                    f"ERROR: failed to clean staged temp files for committed gate WAL {txn_path}"
                )
            _finalize_recovered_wal_unlink(
                txn_path, wal_di, wal_fd, run_dir, dir_fd=eff_dir_fd
            )
            return
        if (
            wal_ver == "v2"
            and not has_truncated_tail
            and tracked
            and "gates.json" in dest_names
            and all(
                _is_reg_dev_ino(run_dir / dest_name, dir_fd=eff_dir_fd) == (True, exp_di)
                for _, dest_name, exp_di in tracked
            )
        ):
            tmp_cleanup_ok = True
            for tmp_name, _, exp_di in tracked:
                if not _unlink_owned_path(run_dir / tmp_name, exp_di, dir_fd=eff_dir_fd):
                    tmp_cleanup_ok = False
            if not tmp_cleanup_ok:
                sys.exit(
                    f"ERROR: failed to clean staged temp files for committed gate WAL {txn_path}"
                )
            _finalize_recovered_wal_unlink(
                txn_path, wal_di, wal_fd, run_dir, dir_fd=eff_dir_fd
            )
            return
        recovery_complete = True
        for tmp_name, dest_name, exp_di in tracked:
            if not _unlink_owned_path(run_dir / dest_name, exp_di, dir_fd=eff_dir_fd):
                recovery_complete = False
            if not _unlink_owned_path(run_dir / tmp_name, exp_di, dir_fd=eff_dir_fd):
                recovery_complete = False
        if not recovery_complete:
            sys.exit(
                f"ERROR: incomplete recovery of uncommitted gate WAL {txn_path}; "
                "resolve filesystem error before starting a new gate transaction"
            )
        _finalize_recovered_wal_unlink(
            txn_path, wal_di, wal_fd, run_dir, dir_fd=eff_dir_fd
        )
    finally:
        if wal_fd is not None:
            os.close(wal_fd)
        if owned_lock_dfd is not None:
            try:
                fcntl.flock(owned_lock_dfd, fcntl.LOCK_UN)
            finally:
                os.close(owned_lock_dfd)


def _step_symlink_chain_to_target(
    start_link: pathlib.Path, data_results_root: pathlib.Path, raw_label: pathlib.Path
) -> tuple[pathlib.Path, bool, pathlib.Path | None]:
    cur = start_link.parent
    pending = [start_link.name]
    touched = cur.is_relative_to(data_results_root) or start_link.is_relative_to(
        data_results_root
    )
    saw_data_sym: pathlib.Path | None = (
        start_link if cur.is_relative_to(data_results_root) else None
    )
    hops = 0
    while pending:
        part = pending.pop(0)
        if part in ("", "."):
            continue
        if part == "..":
            cur = cur.parent
            if cur.is_relative_to(data_results_root):
                touched = True
            continue
        nxt = cur / part
        if cur.is_relative_to(data_results_root) or nxt.is_relative_to(data_results_root):
            touched = True
        if os.path.islink(nxt):
            if cur.is_relative_to(data_results_root) or nxt.is_relative_to(data_results_root):
                saw_data_sym = saw_data_sym or nxt
            hops += 1
            if hops > 64:
                sys.exit(f"ERROR: symbolic link loop while inspecting {raw_label}")
            ltarget = pathlib.Path(os.readlink(nxt))
            if ltarget.is_absolute():
                cur = pathlib.Path("/")
                pending = [*ltarget.parts[1:], *pending]
            else:
                pending = [*ltarget.parts, *pending]
        else:
            cur = nxt
    if cur.is_relative_to(data_results_root):
        touched = True
    return cur, touched, saw_data_sym


def _verify_no_symlink_on_data_results_root(eff_root: pathlib.Path) -> pathlib.Path:
    for rel_sub in (pathlib.Path("data"), pathlib.Path("data") / "results"):
        cand = eff_root / rel_sub
        if os.path.islink(cand):
            sys.exit(f"ERROR: symbolic link is forbidden in evidence root: {cand}")
    return eff_root / "data" / "results"


def _inspect_cli_target_path(
    raw_p: pathlib.Path, data_results_root: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path, bool, pathlib.Path | None]:
    abs_start = raw_p if raw_p.is_absolute() else (pathlib.Path(os.getcwd()) / raw_p)
    cur = pathlib.Path("/")
    pending = list(abs_start.parts[1:])
    touched_data_results = False
    saw_symlink: pathlib.Path | None = None
    hops = 0
    while pending:
        part = pending.pop(0)
        if part in ("", "."):
            continue
        if part == "..":
            cur = cur.parent
            if cur.is_relative_to(data_results_root):
                touched_data_results = True
            continue
        nxt = cur / part
        if cur.is_relative_to(data_results_root) or nxt.is_relative_to(data_results_root):
            touched_data_results = True
        is_last = len(pending) == 0
        if os.path.islink(nxt):
            if is_last or cur.is_relative_to(data_results_root) or nxt.is_relative_to(data_results_root):
                saw_symlink = saw_symlink or nxt
            if is_last:
                resolved_end, end_touched, end_data_sym = _step_symlink_chain_to_target(
                    nxt, data_results_root, raw_p
                )
                if end_touched:
                    touched_data_results = True
                if end_data_sym is not None:
                    saw_symlink = end_data_sym
                return nxt, resolved_end, touched_data_results, saw_symlink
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
    if cur.is_relative_to(data_results_root):
        touched_data_results = True
    return cur, cur, touched_data_results, saw_symlink


def fixed_gate_lock_path_for_out_file(
    root: pathlib.Path, resolved_out_file: pathlib.Path
) -> pathlib.Path:
    digest = hashlib.sha256(str(resolved_out_file).encode("utf-8")).hexdigest()[:24]
    return root / "target" / "locks" / f"record-gates-{digest}.lock"


def fixed_gate_lock_path(root: pathlib.Path, target: pathlib.Path) -> pathlib.Path:
    resolved = target.resolve()
    eff_target = (resolved / "gates.json") if resolved.is_dir() else resolved
    return fixed_gate_lock_path_for_out_file(root, eff_target)


def acquire_gate_lock(lock_path: pathlib.Path, run_dir: pathlib.Path | None) -> int:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(lock_fd)
        if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
            sys.exit(
                f"ERROR: concurrent record_gates.py lock already held at {lock_path}; refusing concurrent write"
            )
        raise
    try:
        os.ftruncate(lock_fd, 0)
        os.lseek(lock_fd, 0, os.SEEK_SET)
        write_all_bytes(lock_fd, f"{os.getpid()}\n".encode("ascii"), lock_path)
        if run_dir is not None and run_dir.is_dir():
            recover_uncommitted_gate_txn(run_dir)
    except BaseException:
        os.close(lock_fd)
        raise
    return lock_fd


def release_gate_lock(lock_fd: int) -> None:
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
    finally:
        os.close(lock_fd)


def commit_new_files_transaction(
    entries: list[tuple[pathlib.Path, bytes, int]],
    *,
    txn_dir: pathlib.Path | None = None,
    pinned_dir_fd: int | None = None,
    expected_evidence_files: dict[str, str | None] | None = None,
    final_pre_commit_check: object = None,
) -> None:
    if not entries:
        return
    target_parent = txn_dir if txn_dir is not None else entries[0][0].parent
    for dest, _, _ in entries:
        if dest.parent != target_parent:
            sys.exit(
                f"ERROR: gate transaction entries must share one directory ({target_parent}), got {dest}"
            )
    create_parents = txn_dir is None and pinned_dir_fd is None
    txn_path = (txn_dir / ".record_gates.txn") if txn_dir is not None else None
    owned_lock_dfd: int | None = None
    if pinned_dir_fd is None:
        if create_parents and not os.path.lexists(target_parent):
            target_parent.mkdir(parents=True, exist_ok=True)
        try:
            owned_lock_dfd = os.open(
                str(target_parent), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            )
        except FileNotFoundError:
            sys.exit(
                f"ERROR: run directory {target_parent} missing or disqualified before gate commit"
            )
        except OSError as exc:
            sys.exit(
                f"ERROR: refusing gate commit on symbolic link or invalid directory {target_parent}: {exc}"
            )
        fcntl.flock(owned_lock_dfd, fcntl.LOCK_EX)
        eff_dir_fd = owned_lock_dfd
    else:
        eff_dir_fd = pinned_dir_fd

    staged: list[tuple[pathlib.Path, pathlib.Path, int, int, int]] = []
    closed_create_fds: set[int] = set()
    txn_fd: int | None = None
    txn_wal_di: tuple[int, int] | None = None
    created_txn_wal = False

    def _remove_owned_wal() -> None:
        if txn_path is None or txn_wal_di is None:
            return
        if txn_fd is not None and os.fstat(txn_fd).st_nlink < 1:
            return
        try:
            os.fsync(eff_dir_fd)
        except OSError:
            return
        if _unlink_owned_path(txn_path, txn_wal_di, dir_fd=eff_dir_fd):
            try:
                os.fsync(eff_dir_fd)
            except OSError:
                pass

    def _verify_owned_wal_intact() -> None:
        if txn_path is None or txn_wal_di is None:
            return
        if (
            txn_fd is None
            or os.fstat(txn_fd).st_nlink < 1
            or _is_reg_dev_ino(txn_path, dir_fd=eff_dir_fd) != (True, txn_wal_di)
        ):
            raise RuntimeError(
                f"gate WAL {txn_path} changed or disappeared before commit completed"
            )

    try:
        if (
            pinned_dir_fd is None
            and txn_dir is not None
            and txn_path is not None
            and _lstat_dev_ino(txn_path, dir_fd=eff_dir_fd) is not None
        ):
            recover_uncommitted_gate_txn(txn_dir, dir_fd=eff_dir_fd)
        for dest, _, _ in entries:
            if _lstat_dev_ino(dest, dir_fd=eff_dir_fd) is not None:
                sys.exit(
                    f"ERROR: refusing to overwrite existing artifact {dest}; record a fresh run instead"
                )
        pending_staged: list[tuple[pathlib.Path, int, int]] = []
        try:
            if txn_path is not None:
                try:
                    txn_fd = os.open(
                        ".record_gates.txn",
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                        0o600,
                        dir_fd=eff_dir_fd,
                    )
                    wst = os.fstat(txn_fd)
                    txn_wal_di = (int(wst.st_dev), int(wst.st_ino))
                    created_txn_wal = True
                except FileExistsError:
                    sys.exit(
                        f"ERROR: refusing to overwrite unrecovered gate WAL {txn_path}"
                    )
                write_all_bytes(txn_fd, b"#record_gates_txn_v3\n", txn_path)
                os.fsync(txn_fd)
                os.fsync(eff_dir_fd)
            for dest, data, mode in entries:

                def _log_wal_before_dentry(
                    tname: str,
                    sdev: int,
                    sino: int,
                    dpath: pathlib.Path = dest,
                ) -> None:
                    if txn_fd is not None and txn_path is not None:
                        rec_bytes = f"{sdev} {sino} {tname} {dpath.name}\n".encode(
                            "utf-8"
                        )
                        write_all_bytes(txn_fd, rec_bytes, txn_path)
                        os.fsync(txn_fd)
                    pending_staged.append((dpath.parent / tname, sdev, sino))

                tmp_path, st_dev, st_ino, create_fd = _stage_temp_file_keep_fd(
                    dest,
                    data,
                    mode,
                    dir_fd=eff_dir_fd,
                    on_before_dentry=_log_wal_before_dentry,
                )
                staged.append((dest, tmp_path, st_dev, st_ino, create_fd))
            if txn_fd is not None and txn_path is not None:
                os.fsync(eff_dir_fd)
        except BaseException:
            for _, _, _, _, s_cfd in staged:
                if s_cfd not in closed_create_fds:
                    try:
                        os.close(s_cfd)
                    except OSError:
                        pass
                    closed_create_fds.add(s_cfd)
            stage_cleanup_ok = True
            for tmp_p, st_dev, st_ino in pending_staged:
                if not _unlink_owned_path(tmp_p, (st_dev, st_ino), dir_fd=eff_dir_fd):
                    stage_cleanup_ok = False
            if created_txn_wal and stage_cleanup_ok:
                _remove_owned_wal()
            raise

        expected_bytes_by_idx = [entry[1] for entry in entries]
        current_idx = -1
        committed = False
        commit_footer_attempted = False
        post_commit_tmp_cleanup_ok = True
        leased_evidence_fds: list[tuple[str, int, tuple[int, int], bool]] = []
        leased_output_fds: list[tuple[str, int, tuple[int, int], bool]] = []
        try:
            _verify_owned_wal_intact()
            # Persist all sidecars and fsync their parent directory BEFORE linking the final
            # commit marker (staged[-1], i.e. gates.json), then fsync the directory again.
            for idx, (dest, tmp_path, st_dev, st_ino, create_fd) in enumerate(staged[:-1]):
                current_idx = idx
                _link_staged_temp_file(
                    tmp_path,
                    dest,
                    (st_dev, st_ino),
                    dir_fd=eff_dir_fd,
                    pinned_src_fd=create_fd,
                )
                os.close(create_fd)
                closed_create_fds.add(create_fd)
            if staged[:-1]:
                os.fsync(eff_dir_fd)
            if staged:
                _verify_owned_wal_intact()
                if callable(final_pre_commit_check):
                    final_pre_commit_check()
                if expected_evidence_files is not None:
                    rflags_ev = (
                        os.O_RDONLY
                        | getattr(os, "O_NOFOLLOW", 0)
                        | getattr(os, "O_NONBLOCK", 0)
                    )
                    for req_name, exp_txt in expected_evidence_files.items():
                        req_path = target_parent / req_name
                        if exp_txt is None:
                            if _lstat_dev_ino(req_path, dir_fd=eff_dir_fd) is not None:
                                sys.exit(
                                    f"ERROR: unexpected {req_path} appeared during T0 gate collection; refusing gate commit"
                                )
                            continue
                        try:
                            ev_fd = os.open(req_name, rflags_ev, dir_fd=eff_dir_fd)
                        except OSError as exc:
                            sys.exit(
                                f"ERROR: {req_path} missing or unreadable before gate commit: {exc}"
                            )
                        ev_leased = False
                        try:
                            ev_st = os.fstat(ev_fd)
                            if not stat.S_ISREG(ev_st.st_mode):
                                sys.exit(
                                    f"ERROR: {req_path} became non-regular before gate commit"
                                )
                            try:
                                fcntl.fcntl(ev_fd, _F_SETSIG, signal.SIGURG)
                                fcntl.fcntl(ev_fd, _F_SETLEASE, fcntl.F_RDLCK)
                                ev_leased = True
                            except OSError as exc:
                                sys.exit(
                                    f"ERROR: {req_path} changed concurrently or has an open writer during gate collection ({exc}); refusing gate commit"
                                )
                            ev_chunks: list[bytes] = []
                            while True:
                                ev_buf = os.read(ev_fd, 65536)
                                if not ev_buf:
                                    break
                                ev_chunks.append(ev_buf)
                            try:
                                cur_txt = b"".join(ev_chunks).decode("utf-8")
                            except UnicodeDecodeError as exc:
                                sys.exit(
                                    f"ERROR: {req_path} invalid UTF-8 before gate commit: {exc}"
                                )
                            ev_di = (int(ev_st.st_dev), int(ev_st.st_ino))
                            dent_st = os.stat(
                                req_name, dir_fd=eff_dir_fd, follow_symlinks=False
                            )
                            if (
                                (int(dent_st.st_dev), int(dent_st.st_ino)) != ev_di
                                or cur_txt != exp_txt
                            ):
                                sys.exit(
                                    f"ERROR: {req_path} changed concurrently during gate collection; refusing gate commit"
                                )
                        except BaseException:
                            if ev_leased:
                                try:
                                    fcntl.fcntl(ev_fd, _F_SETLEASE, fcntl.F_UNLCK)
                                except OSError:
                                    pass
                            os.close(ev_fd)
                            raise
                        leased_evidence_fds.append((req_name, ev_fd, ev_di, ev_leased))
                current_idx = len(staged) - 1
                last_dest, last_tmp, last_dev, last_ino, last_create_fd = staged[-1]
                _link_staged_temp_file(
                    last_tmp,
                    last_dest,
                    (last_dev, last_ino),
                    dir_fd=eff_dir_fd,
                    pinned_src_fd=last_create_fd,
                )
                os.close(last_create_fd)
                closed_create_fds.add(last_create_fd)
                os.fsync(eff_dir_fd)
                _verify_owned_wal_intact()
                rflags_out = (
                    os.O_RDONLY
                    | getattr(os, "O_NOFOLLOW", 0)
                    | getattr(os, "O_NONBLOCK", 0)
                )
                for s_idx, (s_dest, _, s_dev, s_ino, _) in enumerate(staged):
                    s_di = (s_dev, s_ino)
                    try:
                        o_fd = os.open(s_dest.name, rflags_out, dir_fd=eff_dir_fd)
                    except OSError as exc:
                        sys.exit(
                            f"ERROR: committed gate artifact {s_dest} missing or replaced before WAL commit ({exc}); rolling back"
                        )
                    o_leased = False
                    try:
                        o_st = os.fstat(o_fd)
                        if (
                            not stat.S_ISREG(o_st.st_mode)
                            or (int(o_st.st_dev), int(o_st.st_ino)) != s_di
                        ):
                            sys.exit(
                                f"ERROR: gate artifact {s_dest} replaced concurrently before WAL commit; rolling back"
                            )
                        try:
                            fcntl.fcntl(o_fd, _F_SETSIG, signal.SIGURG)
                            fcntl.fcntl(o_fd, _F_SETLEASE, fcntl.F_RDLCK)
                            o_leased = True
                        except OSError as exc:
                            sys.exit(
                                f"ERROR: gate artifact {s_dest} has open concurrent writer before WAL commit ({exc}); rolling back"
                            )
                        o_chunks: list[bytes] = []
                        while True:
                            o_buf = os.read(o_fd, 65536)
                            if not o_buf:
                                break
                            o_chunks.append(o_buf)
                        o_dent = os.stat(
                            s_dest.name, dir_fd=eff_dir_fd, follow_symlinks=False
                        )
                        if (
                            (int(o_dent.st_dev), int(o_dent.st_ino)) != s_di
                            or b"".join(o_chunks) != expected_bytes_by_idx[s_idx]
                        ):
                            sys.exit(
                                f"ERROR: gate artifact {s_dest} modified or replaced concurrently before WAL commit; rolling back"
                            )
                    except BaseException:
                        if o_leased:
                            try:
                                fcntl.fcntl(o_fd, _F_SETLEASE, fcntl.F_UNLCK)
                            except OSError:
                                pass
                        os.close(o_fd)
                        raise
                    leased_output_fds.append((s_dest.name, o_fd, s_di, o_leased))
                def _verify_leased_evidence_dentries() -> None:
                    if expected_evidence_files is None:
                        return
                    for req_name, _, req_di, _ in leased_evidence_fds:
                        try:
                            post_dent = os.stat(
                                req_name, dir_fd=eff_dir_fd, follow_symlinks=False
                            )
                        except OSError as exc:
                            sys.exit(
                                f"ERROR: {target_parent / req_name} disappeared during gate commit ({exc}); rolling back"
                            )
                        if (int(post_dent.st_dev), int(post_dent.st_ino)) != req_di:
                            sys.exit(
                                f"ERROR: {target_parent / req_name} changed concurrently during gate collection; refusing gate commit"
                            )
                    for req_name, exp_txt in expected_evidence_files.items():
                        if exp_txt is None and (
                            _lstat_dev_ino(
                                target_parent / req_name, dir_fd=eff_dir_fd
                            )
                            is not None
                        ):
                            sys.exit(
                                f"ERROR: unexpected {target_parent / req_name} appeared during T0 gate collection; refusing gate commit"
                            )

                # Verify ALL canonical-path, WAL, input-evidence, and output-artifact invariants
                # BEFORE writing COMMITTED\n so COMMITTED\n is NEVER persisted for an unverified
                # transaction, and COMMITTED\n + fsync(txn_fd) is the single atomic commit point!
                if callable(final_pre_commit_check):
                    final_pre_commit_check()
                _verify_owned_wal_intact()
                _verify_leased_evidence_dentries()
                for out_name, _, out_di, _ in leased_output_fds:
                    try:
                        fin_odent = os.stat(
                            out_name, dir_fd=eff_dir_fd, follow_symlinks=False
                        )
                    except OSError as exc:
                        sys.exit(
                            f"ERROR: gate artifact {target_parent / out_name} disappeared before WAL commit ({exc})"
                        )
                    if (int(fin_odent.st_dev), int(fin_odent.st_ino)) != out_di:
                        sys.exit(
                            f"ERROR: gate artifact {target_parent / out_name} replaced before WAL commit"
                        )
                if txn_fd is not None and txn_path is not None:
                    # Once commit_footer_attempted is True, NEVER unlink output artifacts or
                    # .record_gates.txn on error/KeyboardInterrupt: recover_uncommitted_gate_txn
                    # inspects whether the complete COMMITTED\n line reached disk and either
                    # completes temp cleanup (if committed) or rolls back (if truncated).
                    commit_footer_attempted = True
                    write_all_bytes(txn_fd, b"COMMITTED\n", txn_path)
                    os.fsync(txn_fd)
            committed = True
        except _PreexistingDestError as exc:
            rollback_complete = True
            for idx_rb in range(current_idx - 1, -1, -1):
                rb_dest, _, rb_dev, rb_ino, _ = staged[idx_rb]
                if not _unlink_owned_path(rb_dest, (rb_dev, rb_ino), dir_fd=eff_dir_fd):
                    rollback_complete = False
            for _, tmp_p, rb_dev, rb_ino, _ in staged:
                if not _unlink_owned_path(tmp_p, (rb_dev, rb_ino), dir_fd=eff_dir_fd):
                    rollback_complete = False
            if rollback_complete:
                try:
                    os.fsync(eff_dir_fd)
                except OSError:
                    rollback_complete = False
            if rollback_complete:
                _remove_owned_wal()
            sys.exit(
                f"ERROR: refusing to overwrite existing artifact {exc.dest}; record a fresh run instead"
            )
        except BaseException:
            if not committed and not commit_footer_attempted:
                rollback_complete = True
                for idx_rb in range(current_idx, -1, -1):
                    rb_dest, _, rb_dev, rb_ino, _ = staged[idx_rb]
                    if not _unlink_owned_path(rb_dest, (rb_dev, rb_ino), dir_fd=eff_dir_fd):
                        rollback_complete = False
                for _, tmp_p, rb_dev, rb_ino, _ in staged:
                    if not _unlink_owned_path(tmp_p, (rb_dev, rb_ino), dir_fd=eff_dir_fd):
                        rollback_complete = False
                if rollback_complete:
                    try:
                        os.fsync(eff_dir_fd)
                    except OSError:
                        rollback_complete = False
                if rollback_complete:
                    _remove_owned_wal()
            raise
        finally:
            pending_fin_exc: BaseException | None = None
            for _, o_fd, _, o_leased in leased_output_fds:
                if o_leased:
                    try:
                        fcntl.fcntl(o_fd, _F_SETLEASE, fcntl.F_UNLCK)
                    except BaseException as exc_fin:
                        if not isinstance(exc_fin, OSError) and pending_fin_exc is None:
                            pending_fin_exc = exc_fin
                try:
                    os.close(o_fd)
                except BaseException as exc_fin:
                    if not isinstance(exc_fin, OSError) and pending_fin_exc is None:
                        pending_fin_exc = exc_fin
            for _, ev_fd, _, ev_leased in leased_evidence_fds:
                if ev_leased:
                    try:
                        fcntl.fcntl(ev_fd, _F_SETLEASE, fcntl.F_UNLCK)
                    except BaseException as exc_fin:
                        if not isinstance(exc_fin, OSError) and pending_fin_exc is None:
                            pending_fin_exc = exc_fin
                try:
                    os.close(ev_fd)
                except BaseException as exc_fin:
                    if not isinstance(exc_fin, OSError) and pending_fin_exc is None:
                        pending_fin_exc = exc_fin
            if committed and pending_fin_exc is None:
                for _, tmp_p, rb_dev, rb_ino, _ in staged:
                    try:
                        if not _unlink_owned_path(
                            tmp_p, (rb_dev, rb_ino), dir_fd=eff_dir_fd
                        ):
                            post_commit_tmp_cleanup_ok = False
                    except BaseException as exc_fin:
                        post_commit_tmp_cleanup_ok = False
                        if pending_fin_exc is None:
                            pending_fin_exc = exc_fin
                        break
            if pending_fin_exc is not None:
                raise pending_fin_exc
        # Post-commit WAL cleanup: once COMMITTED\n + fsync(txn_fd) succeeded, never roll back
        # committed artifacts; fsync directory after .tmp.* unlinks BEFORE unlinking .record_gates.txn,
        # and retain .record_gates.txn if any .tmp.* unlink or pre-WAL-unlink fsync failed so
        # committed-WAL recovery cleans up the remaining state on the next invocation.
        if committed and post_commit_tmp_cleanup_ok:
            _remove_owned_wal()
    finally:
        for _, _, _, _, create_fd in staged:
            if create_fd in closed_create_fds:
                continue
            try:
                os.close(create_fd)
            except OSError:
                pass
        if txn_fd is not None:
            try:
                os.close(txn_fd)
            except OSError:
                pass
        if owned_lock_dfd is not None:
            try:
                fcntl.flock(owned_lock_dfd, fcntl.LOCK_UN)
            finally:
                os.close(owned_lock_dfd)


def _read_regular_bytes_nofollow(path: pathlib.Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, f"expected regular file, got mode {oct(st.st_mode)}: {path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def load_suite(root: pathlib.Path, suite_id: str) -> tuple[dict, str, bytes]:
    path = root / "benchmarks" / "suites" / f"{suite_id}.yaml"
    try:
        raw_bytes = _read_regular_bytes_nofollow(path)
    except FileNotFoundError:
        sys.exit(f"ERROR: suite file not found: {path}")
    except OSError as exc:
        sys.exit(f"ERROR: unreadable or non-regular suite file {path}: {exc}")
    return (
        yaml.safe_load(raw_bytes.decode("utf-8")),
        hashlib.sha256(raw_bytes).hexdigest(),
        raw_bytes,
    )


def expand_families(suite: dict, group_names: list[str]) -> list[str]:
    groups = suite.get("family_groups") or {}
    out: list[str] = []
    for g in group_names:
        for fam in groups.get(g, []):
            if fam not in out:
                out.append(fam)
    return out


def parse_cpu_list(spec: str) -> set[int]:
    if not isinstance(spec, str) or not spec.strip() or spec.strip() == "unpinned":
        raise ValueError(f"invalid CPU set specification {spec!r}")
    cpus: set[int] = set()
    for token in spec.strip().split(","):
        tok = token.strip()
        if not tok:
            raise ValueError(f"empty CPU token in {spec!r}")
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            if not lo_s.isdigit() or not hi_s.isdigit():
                raise ValueError(f"non-numeric CPU range {tok!r} in {spec!r}")
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"inverted CPU range {tok!r} in {spec!r}")
            cpus.update(range(lo, hi + 1))
        else:
            if not tok.isdigit():
                raise ValueError(f"non-numeric CPU id {tok!r} in {spec!r}")
            cpus.add(int(tok))
    if not cpus:
        raise ValueError(f"empty CPU set {spec!r}")
    return cpus


POWER_FILES = (
    ("cpufreq_boost", "sys/devices/system/cpu/cpufreq/boost"),
    ("intel_no_turbo", "sys/devices/system/cpu/intel_pstate/no_turbo"),
    ("amd_pstate_status", "sys/devices/system/cpu/amd_pstate/status"),
    ("platform_profile", "sys/firmware/acpi/platform_profile"),
    ("governor", "sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
    (
        "energy_performance_preference",
        "sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference",
    ),
    ("scaling_max_freq_khz", "sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq"),
)

CPU_POLICY_FILES = (
    ("scaling_driver", "scaling_driver"),
    ("governor", "scaling_governor"),
    ("energy_performance_preference", "energy_performance_preference"),
    ("scaling_min_freq_khz", "scaling_min_freq"),
    ("scaling_max_freq_khz", "scaling_max_freq"),
    ("cpuinfo_max_freq_khz", "cpuinfo_max_freq"),
    ("related_cpus", "related_cpus"),
)


def read_sys_file(fs_root: pathlib.Path, rel: str) -> str | None:
    try:
        node = fs_root / rel
        return node.read_text(encoding="utf-8").strip() if node.exists() else None
    except (OSError, UnicodeDecodeError):
        return None


def collect_measured_cpu_policies(
    cpus: set[int] | list[int], fs_root: str | pathlib.Path = "/"
) -> dict[str, dict[str, str]]:
    rpath = pathlib.Path(fs_root)
    policies: dict[str, dict[str, str]] = {}
    for cpu_id in sorted({int(c) for c in cpus}):
        base_rel = f"sys/devices/system/cpu/cpu{cpu_id}/cpufreq"
        entry: dict[str, str] = {}
        for key, attr in CPU_POLICY_FILES:
            val = read_sys_file(rpath, f"{base_rel}/{attr}")
            if val is not None:
                entry[key] = val
        policies[str(cpu_id)] = entry
    return policies


def validate_required_cpu_policies(
    label: str,
    policies: dict[str, dict[str, str]],
    expected_cpus: set[int] | list[int],
) -> None:
    want_ids = {str(int(c)) for c in expected_cpus}
    if set(policies) != want_ids:
        sys.exit(
            f"ERROR: {label} CPU policy keys {sorted(policies)} != measured CPUs {sorted(want_ids)}"
        )
    for cid in sorted(want_ids):
        pol = policies.get(cid)
        if not isinstance(pol, dict):
            sys.exit(f"ERROR: {label} CPU {cid} policy must be a mapping (got {pol!r})")
        gov = pol.get("governor")
        max_freq = pol.get("scaling_max_freq_khz")
        if not isinstance(gov, str) or not gov.strip():
            sys.exit(
                f"ERROR: {label} CPU {cid} missing required cpufreq governor attribute ({pol!r})"
            )
        if not isinstance(max_freq, str) or not re.fullmatch(r"[1-9]\d*", max_freq):
            sys.exit(
                f"ERROR: {label} CPU {cid} missing valid positive cpufreq scaling_max_freq_khz ({pol!r})"
            )


def collect_live_host_state(fs_root: str | pathlib.Path = "/") -> dict:
    rpath = pathlib.Path(fs_root)
    power: dict[str, object] = {}
    for name, rel in POWER_FILES:
        val = read_sys_file(rpath, rel)
        if val is not None:
            power[name] = val
    smt = {
        k: v
        for k, v in (
            ("active", read_sys_file(rpath, "sys/devices/system/cpu/smt/active")),
            ("control", read_sys_file(rpath, "sys/devices/system/cpu/smt/control")),
        )
        if v is not None
    }
    if smt:
        power["smt"] = smt

    numa: dict[str, object] | None = None
    node_base = rpath / "sys/devices/system/node"
    try:
        nodes = sorted(int(p.name[4:]) for p in node_base.glob("node[0-9]*") if p.name[4:].isdigit())
    except OSError:
        nodes = []
    if nodes:
        cpulists: dict[str, str] = {}
        for n in nodes:
            txt = read_sys_file(rpath, f"sys/devices/system/node/node{n}/cpulist")
            if txt is not None:
                cpulists[str(n)] = txt
        numa = {"nodes": len(nodes), "cpulists": cpulists}
        bal = read_sys_file(rpath, "proc/sys/kernel/numa_balancing")
        if bal is not None:
            numa["balancing"] = bal

    cpu_base = rpath / "sys/devices/system/cpu"
    try:
        logical_ids = sorted(
            int(p.name[3:]) for p in cpu_base.glob("cpu[0-9]*") if p.name[3:].isdigit()
        )
    except OSError:
        logical_ids = []

    cpu_name: str | None = None
    cpuinfo = read_sys_file(rpath, "proc/cpuinfo")
    for line in (cpuinfo or "").splitlines():
        if line.startswith("model name"):
            cpu_name = line.split(":", 1)[1].strip()
            break
    if not cpu_name:
        cpu_name = platform.processor() or None

    return {
        "hostname": platform.node(),
        "cpu": cpu_name,
        "arch": platform.machine(),
        "logical_cpus": len(logical_ids) or None,
        "numa": numa,
        "power": power or None,
    }


def validate_gate_host_against_manifest(gate_host: dict, manifest_host: dict) -> None:
    power = gate_host.get("power")
    if not isinstance(power, dict) or not power:
        sys.exit("ERROR: live host.power block missing or empty during gate collection")
    if power.get("intel_no_turbo") == "0" or power.get("cpufreq_boost") == "1":
        sys.exit(f"ERROR: CPU turbo/boost is enabled during gate collection ({power})")
    if power.get("intel_no_turbo") != "1" and power.get("cpufreq_boost") != "0":
        sys.exit(
            "ERROR: live host.power lacks turbo-off witness "
            f"(intel_no_turbo='1' or cpufreq_boost='0'): {power}"
        )
    for k in ("hostname", "cpu", "arch", "logical_cpus", "numa", "power"):
        if gate_host.get(k) != manifest_host.get(k):
            sys.exit(
                f"ERROR: live gate host.{k}={gate_host.get(k)!r} != run.yaml host.{k}={manifest_host.get(k)!r}"
            )


def snapshot_and_verify_launcher_bundle(
    binary: pathlib.Path,
) -> tuple[str, str, str, bytes, bytes, bytes]:
    try:
        binary_bytes = _read_regular_bytes_nofollow(binary)
    except OSError as exc:
        sys.exit(f"ERROR: unreadable or non-regular launcher binary {binary}: {exc}")
    binary_sha256 = hashlib.sha256(binary_bytes).hexdigest()
    elf_path = binary.parent / "pbench"
    lock_path = binary.parent / "Cargo.lock.resolved"
    try:
        elf_bytes = _read_regular_bytes_nofollow(elf_path)
    except FileNotFoundError:
        sys.exit(f"ERROR: sibling pbench ELF not found next to {binary}")
    except OSError as exc:
        sys.exit(f"ERROR: unreadable or non-regular sibling pbench ELF {elf_path}: {exc}")
    try:
        lock_bytes = _read_regular_bytes_nofollow(lock_path)
    except FileNotFoundError:
        sys.exit(f"ERROR: sibling Cargo.lock.resolved not found next to {binary}")
    except OSError as exc:
        sys.exit(
            f"ERROR: unreadable or non-regular sibling Cargo.lock.resolved {lock_path}: {exc}"
        )
    elf_sha256 = hashlib.sha256(elf_bytes).hexdigest()
    lock_sha256 = hashlib.sha256(lock_bytes).hexdigest()
    launcher_text = binary_bytes.decode("utf-8", errors="replace")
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
    return binary_sha256, elf_sha256, lock_sha256, binary_bytes, elf_bytes, lock_bytes


def verify_launcher_elf_and_lock(binary: pathlib.Path) -> tuple[str, str, str]:
    binary_sha256, elf_sha256, lock_sha256, _, _, _ = snapshot_and_verify_launcher_bundle(binary)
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
    codegen_sha = kv.get("build.codegen_sha256", "")
    mpi_ver = kv.get("mpi.library_version", "")
    mpi_sha = kv.get("mpi.library_sha256", "")
    fftw_raw = kv.get("fftw.available", "")
    fftw_f64 = kv.get("fftw.f64_version", "")
    fftw_f64_sha = kv.get("fftw.f64_sha256", "")
    fftw_f32 = kv.get("fftw.f32_version", "")
    fftw_f32_sha = kv.get("fftw.f32_sha256", "")
    t0_base_run = kv.get("t0.baseline_run")
    t0_base_sha = kv.get("t0.baseline_evidence_sha256")
    t0_reg_commit = kv.get("t0.registration_commit")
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
    if not re.fullmatch(r"[0-9a-f]{64}", codegen_sha):
        sys.exit(
            f"ERROR: {binary} reported invalid build.codegen_sha256={codegen_sha!r}; "
            "build via scripts/build_for_pencil_rev.sh"
        )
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
    result: dict[str, object] = {
        "library_commit": commit,
        "library_dirty": is_dirty,
        "build_profile": profile,
        "build_rustc": rustc,
        "build_codegen_sha256": codegen_sha,
        "mpi_library_version": mpi_ver,
        "mpi_library_sha256": mpi_sha,
        "fftw_available": fftw_ok,
        "fftw_f64_version": fftw_f64,
        "fftw_f64_sha256": fftw_f64_sha,
        "fftw_f32_version": fftw_f32,
        "fftw_f32_sha256": fftw_f32_sha,
    }
    if "build.measured_api" in kv:
        result["build_measured_api"] = kv["build.measured_api"]
    if t0_base_run is not None or t0_base_sha is not None:
        if not t0_base_run or not t0_base_sha or not re.fullmatch(r"[0-9a-f]{64}", t0_base_sha):
            sys.exit(
                f"ERROR: {binary} reported invalid t0.baseline_run={t0_base_run!r} / "
                f"t0.baseline_evidence_sha256={t0_base_sha!r}"
            )
        result["t0_baseline_run"] = t0_base_run
        result["t0_baseline_evidence_sha256"] = t0_base_sha
        if t0_reg_commit is not None:
            if not re.fullmatch(r"[0-9a-f]{40}", t0_reg_commit):
                sys.exit(
                    f"ERROR: {binary} reported invalid t0.registration_commit={t0_reg_commit!r}"
                )
            result["t0_registration_commit"] = t0_reg_commit
    elif t0_reg_commit is not None:
        sys.exit(f"ERROR: {binary} reported t0.registration_commit without t0.baseline_run")
    return result


def main(
    argv: list[str] | None = None, *, root_override: pathlib.Path | None = None
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite_id", help="Suite id (pencil-local or pencil-distributed)")
    parser.add_argument(
        "--binary",
        help="Path to built pbench-launch executable (defaults to <run-dir>/run.yaml binary.path when --run-dir is provided)",
    )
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
    parser.add_argument(
        "--unpinned",
        action="store_true",
        help="Skip pinned.sh CPU-set wrapper (permitted only without --run-dir for local/CI smoke checks)",
    )
    args = parser.parse_args(argv)

    if not args.out and not args.run_dir:
        sys.exit("ERROR: specify --out <path> or --run-dir <dir>")
    if not args.binary and not args.run_dir:
        sys.exit("ERROR: specify --binary <path> (or --run-dir <dir> with run.yaml binary.path)")
    if args.run_dir and args.unpinned:
        sys.exit("ERROR: --unpinned is not permitted when recording gates into a timed --run-dir")
    eff_root = (
        root_override.resolve()
        if root_override is not None
        else pathlib.Path(__file__).resolve().parent.parent
    )
    data_results_root = _verify_no_symlink_on_data_results_root(eff_root)
    orig_raw_run_dir = pathlib.Path(args.run_dir) if args.run_dir else None
    orig_raw_out_arg = pathlib.Path(args.out) if args.out else None

    pre_resolved_run_dir: pathlib.Path | None = None
    if orig_raw_run_dir is not None:
        _, pre_resolved_run_dir, _, _ = _inspect_cli_target_path(
            orig_raw_run_dir, data_results_root
        )
    pre_raw_out_input = (
        orig_raw_out_arg
        if orig_raw_out_arg is not None
        else (pathlib.Path(str(pre_resolved_run_dir)) / "gates.json")
    )
    _, pre_locked_out_path, _, _ = _inspect_cli_target_path(
        pre_raw_out_input, data_results_root
    )
    if pre_resolved_run_dir is not None and pre_locked_out_path != (
        pre_resolved_run_dir / "gates.json"
    ):
        sys.exit(
            f"ERROR: --run-dir {pre_resolved_run_dir} cannot be combined with external --out {pre_locked_out_path}"
        )
    lock_path = fixed_gate_lock_path_for_out_file(eff_root, pre_locked_out_path)
    # Acquire per-target gate lock BEFORE any directory existence checks, WAL recovery, or mkdir!
    lock_fd = acquire_gate_lock(lock_path, None)

    pinned_dir_fd: int | None = None
    try:
        # Re-inspect BOTH raw CLI paths AFTER acquiring lock_fd to catch any TOCTOU symlink swap!
        data_results_root = _verify_no_symlink_on_data_results_root(eff_root)
        resolved_run_dir: pathlib.Path | None = None
        leaf_run_dir: pathlib.Path | None = None
        run_dir_saw_symlink: pathlib.Path | None = None
        if orig_raw_run_dir is not None:
            leaf_run_dir, resolved_run_dir, _, run_dir_saw_symlink = _inspect_cli_target_path(
                orig_raw_run_dir, data_results_root
            )
            args.run_dir = str(resolved_run_dir)
        post_raw_out_input = (
            orig_raw_out_arg
            if orig_raw_out_arg is not None
            else (pathlib.Path(str(resolved_run_dir)) / "gates.json")
        )
        leaf_out, out_path, is_under_data_results, out_saw_symlink = _inspect_cli_target_path(
            post_raw_out_input, data_results_root
        )
        args.out = str(out_path)
        bad_symlink = run_dir_saw_symlink or out_saw_symlink
        if (
            bad_symlink is not None
            or os.path.islink(leaf_out)
            or (leaf_run_dir is not None and os.path.islink(leaf_run_dir))
        ):
            sys.exit(
                f"ERROR: refusing symbolic link target {bad_symlink or leaf_run_dir or leaf_out}; "
                "record a fresh run instead"
            )
        if out_path != pre_locked_out_path:
            sys.exit(
                f"ERROR: output path target changed concurrently during lock acquisition "
                f"({pre_locked_out_path} -> {out_path}); refusing write"
            )
        if resolved_run_dir is not None and out_path != (resolved_run_dir / "gates.json"):
            sys.exit(
                f"ERROR: --run-dir {resolved_run_dir} cannot be combined with external --out {out_path}"
            )
        if resolved_run_dir is not None:
            try:
                pinned_dir_fd = os.open(
                    str(resolved_run_dir), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                )
            except FileNotFoundError:
                sys.exit(f"ERROR: run directory not found: {resolved_run_dir}")
            except OSError as exc:
                sys.exit(f"ERROR: cannot open run directory {resolved_run_dir}: {exc}")
        else:
            if is_under_data_results:
                sys.exit(
                    f"ERROR: refusing standalone --out under data/results/ ({leaf_out}); "
                    "pass --run-dir on an existing run with run.yaml instead"
                )
            if os.path.lexists(out_path) or os.path.lexists(leaf_out):
                sys.exit(
                    f"ERROR: refusing to overwrite existing {leaf_out}; record a fresh run instead"
                )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                pinned_dir_fd = os.open(
                    str(out_path.parent), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                )
            except OSError as exc:
                sys.exit(f"ERROR: cannot pin output parent directory {out_path.parent}: {exc}")

        try:
            fcntl.flock(pinned_dir_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                sys.exit(
                    f"ERROR: target directory {resolved_run_dir or out_path.parent} is locked by a concurrent writer"
                )
            sys.exit(
                f"ERROR: failed to lock target directory {resolved_run_dir or out_path.parent}: {exc}"
            )
        pinned_st = os.fstat(pinned_dir_fd)
        pinned_parent_dev_ino = (int(pinned_st.st_dev), int(pinned_st.st_ino))

        def verify_pinned_output_invariant(stage_label: str) -> None:
            cur_dr_root = _verify_no_symlink_on_data_results_root(eff_root)
            cur_rdir: pathlib.Path | None = None
            cur_leaf_rdir: pathlib.Path | None = None
            cur_rdir_sym: pathlib.Path | None = None
            if orig_raw_run_dir is not None:
                cur_leaf_rdir, cur_rdir, _, cur_rdir_sym = _inspect_cli_target_path(
                    orig_raw_run_dir, cur_dr_root
                )
            cur_raw_out = (
                orig_raw_out_arg
                if orig_raw_out_arg is not None
                else (pathlib.Path(str(cur_rdir)) / "gates.json")
            )
            cur_leaf_out, cur_out, cur_under_data, cur_out_sym = _inspect_cli_target_path(
                cur_raw_out, cur_dr_root
            )
            cur_bad_sym = cur_rdir_sym or cur_out_sym
            if (
                cur_bad_sym is not None
                or os.path.islink(cur_leaf_out)
                or (cur_leaf_rdir is not None and os.path.islink(cur_leaf_rdir))
            ):
                sys.exit(
                    f"ERROR: {stage_label}: refusing symbolic link target "
                    f"{cur_bad_sym or cur_leaf_rdir or cur_leaf_out}"
                )
            if orig_raw_run_dir is None and cur_under_data:
                sys.exit(
                    f"ERROR: {stage_label}: refusing standalone --out under data/results/ ({cur_leaf_out})"
                )
            if cur_out != pre_locked_out_path or _lstat_dev_ino(cur_out.parent) != pinned_parent_dev_ino:
                sys.exit(
                    f"ERROR: {stage_label}: output parent directory changed during gate collection "
                    f"(expected {pre_locked_out_path.parent} inode {pinned_parent_dev_ino})"
                )
            if orig_raw_run_dir is not None:
                try:
                    ry_st = os.stat("run.yaml", dir_fd=pinned_dir_fd, follow_symlinks=False)
                except FileNotFoundError:
                    sys.exit(
                        f"ERROR: {stage_label}: missing {cur_rdir / 'run.yaml'}"
                    )
                if not stat.S_ISREG(ry_st.st_mode):
                    sys.exit(
                        f"ERROR: {stage_label}: {cur_rdir}/run.yaml must be a regular file"
                    )

        # Pin and verify the output directory FD BEFORE any WAL recovery or file mutation!
        verify_pinned_output_invariant("post-lock")

        if resolved_run_dir is not None:
            early_run_dir = resolved_run_dir
            recover_uncommitted_gate_txn(early_run_dir, dir_fd=pinned_dir_fd)
            if _lstat_dev_ino(out_path, dir_fd=pinned_dir_fd) is not None:
                sys.exit(
                    f"ERROR: refusing to overwrite existing {out_path}; record a fresh run instead"
                )
            for immutable_name in ("gates.json", "pbench-launch", "Cargo.lock.resolved", "suite.yaml"):
                imm_path = early_run_dir / immutable_name
                if _lstat_dev_ino(imm_path, dir_fd=pinned_dir_fd) is not None:
                    sys.exit(
                        f"ERROR: refusing to overwrite existing run artifact {imm_path}; record a fresh run instead"
                    )
            dir_names = sorted(os.listdir(pinned_dir_fd))
            existing_gate_guards = [
                n for n in dir_names if re.fullmatch(r"gates-.*\.guard", n)
            ]
            if existing_gate_guards:
                sys.exit(
                    f"ERROR: refusing to overwrite existing gate guard logs in {early_run_dir}: "
                    f"{existing_gate_guards}"
                )
            is_reg_cpup, _ = _is_reg_dev_ino(
                early_run_dir / "cpu-policies.json", dir_fd=pinned_dir_fd
            )
            if not is_reg_cpup:
                sys.exit(
                    f"ERROR: missing {early_run_dir / 'cpu-policies.json'} from timed run; "
                    "refusing to collect gates on unverified or rejected timing run"
                )
        else:
            if out_path.name == "gates.json":
                recover_uncommitted_gate_txn(out_path.parent, dir_fd=pinned_dir_fd)
            if _lstat_dev_ino(out_path, dir_fd=pinned_dir_fd) is not None:
                sys.exit(
                    f"ERROR: refusing to overwrite existing {leaf_out}; record a fresh run instead"
                )

        return _run_record_gates(
            args,
            out_path,
            root_override=root_override,
            pinned_dir_fd=pinned_dir_fd,
            pre_commit_check=lambda: verify_pinned_output_invariant("pre-commit"),
        )
    finally:
        if pinned_dir_fd is not None:
            try:
                os.close(pinned_dir_fd)
            except OSError:
                pass
        release_gate_lock(lock_fd)


def verify_clean_matching_measurement_harness(
    root: pathlib.Path,
    checker,
    recorded_harness_commit: str,
    stage_label: str,
) -> None:
    dirty_proc = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "status",
            "--porcelain",
            "--untracked-files=no",
            "--",
            "benchmarks/suites",
            *checker.MEASUREMENT_HARNESS_PATHS,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if dirty_proc.returncode != 0 or dirty_proc.stdout.strip():
        sys.exit(
            f"ERROR: {stage_label}: working-tree measurement harness or suite files have "
            f"uncommitted modifications:\n{dirty_proc.stdout.strip()}"
        )
    head_proc = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if head_proc.returncode != 0 or not head_proc.stdout.strip():
        sys.exit(f"ERROR: {stage_label}: cannot resolve git HEAD in {root}")
    head_cm = head_proc.stdout.strip()
    ok_h, h_err = checker.harness_measurement_sources_match(
        root, recorded_harness_commit, head_cm
    )
    if not ok_h:
        sys.exit(
            f"ERROR: {stage_label}: current measurement harness ({head_cm[:12]}) differs from "
            f"timed run.yaml harness.commit ({recorded_harness_commit[:12]}): {h_err}"
        )


def _verify_run_dir_t0_policy_and_pin(
    *,
    root: pathlib.Path,
    rdir_obj: pathlib.Path,
    manifest: dict,
    manifest_lib_commit: str,
    binary_bytes: bytes,
    preloaded_binfo_txt: str | None,
    pinned_dir_fd: int | None,
    pre_commit_check: object,
) -> tuple[object, str, str | None, str | None]:
    checker_path = root / "scripts" / "check_t0_gates.py"
    spec = importlib.util.spec_from_file_location("check_t0_gates", checker_path)
    if spec is None or spec.loader is None or not checker_path.is_file():
        sys.exit(f"ERROR: missing required gate checker {checker_path}")
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    gates_yaml = root / "benchmarks" / "t0-gates.yaml"
    trusted_ref: str | None = None
    trusted_main_ref: str | None = None
    if (root / ".git").exists():
        try:
            trusted_main_ref = checker.resolve_trusted_main_ref(root)
        except ValueError as exc:
            sys.exit(f"ERROR: {exc}")
        trusted_ref = trusted_main_ref
        try:
            wt_raw = _read_regular_file_utf8_strict(gates_yaml)
            wt_cfg = yaml.safe_load(wt_raw)
            wt_t0_sha, _, _ = checker.validate_gates_config(wt_cfg, gates_yaml)
        except FileNotFoundError:
            sys.exit(f"ERROR: missing required {gates_yaml}")
        except (OSError, UnicodeDecodeError, ValueError, yaml.YAMLError) as exc:
            sys.exit(f"ERROR: invalid {gates_yaml}: {exc}")
    else:
        try:
            _read_regular_file_utf8_strict(gates_yaml)
        except FileNotFoundError:
            sys.exit(f"ERROR: missing required {gates_yaml}")
        except (OSError, UnicodeDecodeError) as exc:
            sys.exit(f"ERROR: unreadable or non-regular {gates_yaml}: {exc}")
        wt_t0_sha = None
    try:
        gcfg, gsrc = checker.load_gates_config_dict(
            gates_yaml, root, trusted_gates_ref=trusted_ref
        )
        t0_sha, _, _ = checker.validate_gates_config(gcfg, gsrc)
        active_t0 = checker.parse_active_t0_baselines(gcfg, gsrc)
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")
    if wt_t0_sha is not None and wt_t0_sha != t0_sha:
        sys.exit(
            f"ERROR: working-tree {gates_yaml} baseline_commit={wt_t0_sha} differs from "
            f"trusted main baseline_commit={t0_sha}"
        )
    pinned_reg: str | None = None
    preloaded_t0_pin_txt: str | None = None
    if manifest_lib_commit != t0_sha:
        if callable(pre_commit_check):
            pre_commit_check()
        try:
            preloaded_t0_pin_txt = _read_regular_file_utf8_strict(
                rdir_obj / "t0_baseline.txt", dir_fd=pinned_dir_fd
            )
        except FileNotFoundError:
            sys.exit(
                f"ERROR: {rdir_obj}: non-T0 candidate run is missing pre-measurement t0_baseline.txt pin"
            )
        except (OSError, UnicodeDecodeError) as exc:
            sys.exit(
                f"ERROR: unreadable or non-regular {rdir_obj / 't0_baseline.txt'}: {exc}"
            )
        try:
            _, _, pinned_reg = checker.resolve_pinned_t0_baseline(
                root,
                rdir_obj,
                manifest,
                launcher_bytes_override=binary_bytes,
                binfo_text_override=preloaded_binfo_txt,
                t0_pin_text_override=preloaded_t0_pin_txt,
                active_t0_baselines=active_t0,
                trusted_gates_ref=trusted_ref,
                trusted_main_ref=trusted_main_ref,
            )
        except ValueError as exc:
            sys.exit(f"ERROR: {exc}")
    return checker, t0_sha, pinned_reg, preloaded_t0_pin_txt


def _run_record_gates(
    args: argparse.Namespace,
    out_path: pathlib.Path,
    *,
    root_override: pathlib.Path | None = None,
    pinned_dir_fd: int | None = None,
    pre_commit_check: object = None,
) -> int:

    root = (
        root_override.resolve()
        if root_override is not None
        else pathlib.Path(__file__).resolve().parent.parent
    )
    suite, suite_sha256, suite_raw_bytes = load_suite(root, args.suite_id)
    preloaded_raw_m_txt: str | None = None
    preloaded_manifest: dict | None = None
    preloaded_cpu_pol_txt: str | None = None
    preloaded_binfo_txt: str | None = None
    preloaded_t0_pin_txt: str | None = None
    if args.run_dir:
        rdir_obj = pathlib.Path(args.run_dir)
        try:
            raw_m_txt = _read_regular_file_utf8_strict(
                rdir_obj / "run.yaml", dir_fd=pinned_dir_fd
            )
        except FileNotFoundError:
            sys.exit(f"ERROR: missing {rdir_obj / 'run.yaml'}")
        except (OSError, UnicodeDecodeError) as exc:
            sys.exit(f"ERROR: unreadable {rdir_obj / 'run.yaml'}: {exc}")
        preloaded_raw_m_txt = raw_m_txt
        loaded_m = yaml.safe_load(raw_m_txt)
        if not isinstance(loaded_m, dict):
            sys.exit(f"ERROR: {rdir_obj / 'run.yaml'} must be a YAML mapping")
        preloaded_manifest = loaded_m
        try:
            preloaded_cpu_pol_txt = _read_regular_file_utf8_strict(
                rdir_obj / "cpu-policies.json", dir_fd=pinned_dir_fd
            )
        except FileNotFoundError:
            sys.exit(
                f"ERROR: missing {rdir_obj / 'cpu-policies.json'} from timed run; "
                "refusing to collect gates on unverified or rejected timing run"
            )
        except (OSError, UnicodeDecodeError) as exc:
            sys.exit(f"ERROR: unreadable {rdir_obj / 'cpu-policies.json'}: {exc}")
        try:
            preloaded_binfo_txt = _read_regular_file_utf8_strict(
                rdir_obj / "binary-info.txt", dir_fd=pinned_dir_fd
            )
        except FileNotFoundError:
            sys.exit(f"ERROR: missing {rdir_obj / 'binary-info.txt'} from timed run")
        except (OSError, UnicodeDecodeError) as exc:
            sys.exit(f"ERROR: unreadable {rdir_obj / 'binary-info.txt'}: {exc}")

    eff_binary_arg = args.binary
    if not eff_binary_arg:
        assert preloaded_manifest is not None
        eff_binary_arg = str(((preloaded_manifest.get("binary") or {}).get("path")) or "")
        if not eff_binary_arg:
            sys.exit(f"ERROR: {args.run_dir}/run.yaml lacks binary.path; pass --binary explicitly")
    binary = pathlib.Path(eff_binary_arg).resolve()
    if not binary.is_file():
        sys.exit(f"ERROR: binary not found: {binary}")

    (
        binary_sha256,
        pbench_elf_sha256,
        resolved_lock_sha256,
        binary_bytes,
        elf_bytes,
        lock_bytes,
    ) = snapshot_and_verify_launcher_bundle(binary)

    # Verify launcher SHA-256 and non-T0 pairing witnesses against run.yaml BEFORE executing staged_launch (`pbench-launch info`)!
    preloaded_checker: object = None
    preverified_t0_sha: str | None = None
    preverified_pinned_reg: str | None = None
    if preloaded_manifest is not None:
        recorded_bin_sha = (preloaded_manifest.get("binary") or {}).get("sha256")
        if binary_sha256 != recorded_bin_sha:
            sys.exit(
                f"ERROR: binary sha256={binary_sha256} != run.yaml binary.sha256={recorded_bin_sha}"
            )
        manifest_lib_commit = (preloaded_manifest.get("library") or {}).get("commit")
        if not isinstance(manifest_lib_commit, str) or not re.fullmatch(
            r"[0-9a-f]{40}", manifest_lib_commit
        ):
            sys.exit(
                f"ERROR: {args.run_dir}/run.yaml requires 40-hex library.commit (got {manifest_lib_commit!r})"
            )
        (
            preloaded_checker,
            preverified_t0_sha,
            preverified_pinned_reg,
            preloaded_t0_pin_txt,
        ) = _verify_run_dir_t0_policy_and_pin(
            root=root,
            rdir_obj=pathlib.Path(args.run_dir),
            manifest=preloaded_manifest,
            manifest_lib_commit=manifest_lib_commit,
            binary_bytes=binary_bytes,
            preloaded_binfo_txt=preloaded_binfo_txt,
            pinned_dir_fd=pinned_dir_fd,
            pre_commit_check=pre_commit_check,
        )

    with tempfile.TemporaryDirectory(prefix="pbench-gates-bin-") as staged_tmp:
        staged_bin_dir = pathlib.Path(staged_tmp) / "bin"
        staged_bin_dir.mkdir(parents=True, exist_ok=True)
        staged_elf = staged_bin_dir / "pbench"
        staged_elf.write_bytes(elf_bytes)
        staged_elf.chmod(0o755)
        staged_lock = staged_bin_dir / "Cargo.lock.resolved"
        staged_lock.write_bytes(lock_bytes)
        staged_lock.chmod(0o644)
        staged_launch = staged_bin_dir / "pbench-launch"
        staged_launch.write_bytes(binary_bytes)
        staged_launch.chmod(0o755)

        ident = query_binary_identity(staged_launch, args.allow_dirty, args.allow_nonrelease)
        return _run_record_gates_with_snapshot(
            args=args,
            out_path=out_path,
            root=root,
            suite=suite,
            suite_sha256=suite_sha256,
            suite_raw_bytes=suite_raw_bytes,
            staged_launch=staged_launch,
            binary_bytes=binary_bytes,
            lock_bytes=lock_bytes,
            binary_sha256=binary_sha256,
            pbench_elf_sha256=pbench_elf_sha256,
            resolved_lock_sha256=resolved_lock_sha256,
            ident=ident,
            pinned_dir_fd=pinned_dir_fd,
            pre_commit_check=pre_commit_check,
            preloaded_raw_m_txt=preloaded_raw_m_txt,
            preloaded_manifest=preloaded_manifest,
            preloaded_cpu_pol_txt=preloaded_cpu_pol_txt,
            preloaded_binfo_txt=preloaded_binfo_txt,
            preloaded_t0_pin_txt=preloaded_t0_pin_txt,
            preloaded_checker=preloaded_checker,
            preverified_t0_sha=preverified_t0_sha,
            preverified_pinned_reg=preverified_pinned_reg,
        )


def _run_record_gates_with_snapshot(
    *,
    args: argparse.Namespace,
    out_path: pathlib.Path,
    root: pathlib.Path,
    suite: dict,
    suite_sha256: str,
    suite_raw_bytes: bytes,
    staged_launch: pathlib.Path,
    binary_bytes: bytes,
    lock_bytes: bytes,
    binary_sha256: str,
    pbench_elf_sha256: str,
    resolved_lock_sha256: str,
    ident: dict[str, object],
    pinned_dir_fd: int | None = None,
    pre_commit_check: object = None,
    preloaded_raw_m_txt: str | None = None,
    preloaded_manifest: dict | None = None,
    preloaded_cpu_pol_txt: str | None = None,
    preloaded_binfo_txt: str | None = None,
    preloaded_t0_pin_txt: str | None = None,
    preloaded_checker: object = None,
    preverified_t0_sha: str | None = None,
    preverified_pinned_reg: str | None = None,
) -> int:
    binary = staged_launch
    library_commit = str(ident["library_commit"])

    gate_host_before = collect_live_host_state()
    manifest_host: dict | None = None
    run_dir_path: pathlib.Path | None = None
    pinned_cpu_sets: dict[str, str] | None = None
    measured_cpus: list[int] = []
    cpu_policies_before: dict[str, dict[str, str]] = {}
    timed_cpu_policies: dict[str, dict[str, str]] | None = None
    recorded_harness_commit: str | None = None
    checker_mod = None
    if args.run_dir:
        run_dir = pathlib.Path(args.run_dir)
        run_dir_path = run_dir
        dest_gates = pathlib.Path(args.out) if args.out else (run_dir / "gates.json")
        if _lstat_dev_ino(dest_gates, dir_fd=pinned_dir_fd) is not None:
            sys.exit(
                f"ERROR: refusing to overwrite existing {dest_gates}; record a fresh run instead"
            )
        manifest_path = run_dir / "run.yaml"
        if preloaded_raw_m_txt is None:
            preloaded_raw_m_txt = _read_regular_file_utf8_strict(
                manifest_path, dir_fd=pinned_dir_fd
            )
        manifest = (
            preloaded_manifest
            if preloaded_manifest is not None
            else yaml.safe_load(preloaded_raw_m_txt)
        )
        manifest_host = manifest.get("host") or {}
        validate_gate_host_against_manifest(gate_host_before, manifest_host)
        raw_sets = (manifest.get("threads") or {}).get("cpu_sets")
        if not isinstance(raw_sets, dict) or not raw_sets:
            sys.exit(f"ERROR: {manifest_path} missing threads.cpu_sets for pinned gate collection")
        pinned_cpu_sets = {str(k): str(v) for k, v in raw_sets.items()}
        try:
            measured_cpus = sorted(
                {c for spec in pinned_cpu_sets.values() for c in parse_cpu_list(spec)}
            )
        except ValueError as exc:
            sys.exit(f"ERROR: {manifest_path} invalid threads.cpu_sets: {exc}")
        cpu_policies_before = collect_measured_cpu_policies(measured_cpus)
        validate_required_cpu_policies("live pre-gate", cpu_policies_before, measured_cpus)
        timed_pol_path = run_dir / "cpu-policies.json"
        raw_timed_pol = (
            preloaded_cpu_pol_txt
            if preloaded_cpu_pol_txt is not None
            else _read_regular_file_utf8_strict(timed_pol_path, dir_fd=pinned_dir_fd)
        )
        if preloaded_cpu_pol_txt is None:
            preloaded_cpu_pol_txt = raw_timed_pol
        timed_cpu_policies = json.loads(raw_timed_pol)
        validate_required_cpu_policies(str(timed_pol_path), timed_cpu_policies, measured_cpus)
        if cpu_policies_before != timed_cpu_policies:
            sys.exit(
                f"ERROR: measured CPU frequency policy changed since timed run: "
                f"timed={timed_cpu_policies!r} vs current={cpu_policies_before!r}"
            )
        if (manifest.get("library") or {}).get("commit") != library_commit:
            sys.exit(
                f"ERROR: binary pencil.commit={library_commit} != run.yaml library.commit={(manifest.get('library') or {}).get('commit')}"
            )
        checker_mod = preloaded_checker
        if preverified_t0_sha is None:
            (
                checker_mod,
                preverified_t0_sha,
                preverified_pinned_reg,
                _fb_t0_pin_txt,
            ) = _verify_run_dir_t0_policy_and_pin(
                root=root,
                rdir_obj=run_dir,
                manifest=manifest,
                manifest_lib_commit=library_commit,
                binary_bytes=binary_bytes,
                preloaded_binfo_txt=preloaded_binfo_txt,
                pinned_dir_fd=pinned_dir_fd,
                pre_commit_check=pre_commit_check,
            )
            if preloaded_t0_pin_txt is None:
                preloaded_t0_pin_txt = _fb_t0_pin_txt
        if library_commit != preverified_t0_sha:
            if ident.get("t0_registration_commit") != preverified_pinned_reg:
                sys.exit(
                    f"ERROR: {binary} t0.registration_commit={ident.get('t0_registration_commit')!r} "
                    f"!= t0_baseline.txt {preverified_pinned_reg!r}"
                )
        if manifest.get("suite_id") != args.suite_id:
            sys.exit(
                f"ERROR: run.yaml suite_id={manifest.get('suite_id')!r} != {args.suite_id!r}"
            )
        if manifest.get("suite_sha256") != suite_sha256:
            sys.exit(
                f"ERROR: run.yaml suite_sha256={manifest.get('suite_sha256')!r} != "
                f"current suite SHA-256 {suite_sha256!r}"
            )
        if (root / ".git").exists():
            harness_meta = manifest.get("harness")
            if (
                not isinstance(harness_meta, dict)
                or harness_meta.get("dirty") is not False
                or not isinstance(harness_meta.get("commit"), str)
                or not re.fullmatch(r"[0-9a-f]{40}", harness_meta["commit"])
            ):
                sys.exit(
                    f"ERROR: {manifest_path} requires clean 40-hex harness.commit (got {harness_meta!r})"
                )
            h_commit = harness_meta["commit"]
            git_suite = subprocess.run(
                [
                    "git",
                    "-C",
                    str(root),
                    "show",
                    f"{h_commit}:benchmarks/suites/{args.suite_id}.yaml",
                ],
                capture_output=True,
                check=False,
            )
            if git_suite.returncode != 0:
                sys.exit(
                    f"ERROR: cannot resolve benchmarks/suites/{args.suite_id}.yaml at harness.commit={h_commit}"
                )
            committed_suite_sha = hashlib.sha256(git_suite.stdout).hexdigest()
            if committed_suite_sha != suite_sha256:
                sys.exit(
                    f"ERROR: working-tree suite SHA-256 {suite_sha256} != committed suite SHA-256 "
                    f"{committed_suite_sha} at harness.commit={h_commit}"
                )
            recorded_harness_commit = h_commit
            if checker_mod is None:
                spec_h = importlib.util.spec_from_file_location(
                    "check_t0_gates", root / "scripts" / "check_t0_gates.py"
                )
                assert spec_h and spec_h.loader
                checker_mod = importlib.util.module_from_spec(spec_h)
                spec_h.loader.exec_module(checker_mod)
            verify_clean_matching_measurement_harness(
                root, checker_mod, recorded_harness_commit, "pre-gate"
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
        raw_binfo = (
            preloaded_binfo_txt
            if preloaded_binfo_txt is not None
            else _read_regular_file_utf8_strict(binfo_path, dir_fd=pinned_dir_fd)
        )
        if preloaded_binfo_txt is None:
            preloaded_binfo_txt = raw_binfo
        binfo_kv: dict[str, str] = {}
        for line in raw_binfo.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                binfo_kv[k.strip()] = v.strip()
        expected_binfo = {
            "pencil.commit": library_commit,
            "pencil.dirty": "true" if ident["library_dirty"] else "false",
            "build.profile": str(ident["build_profile"]),
            "build.rustc": str(ident["build_rustc"]),
            "build.codegen_sha256": str(ident["build_codegen_sha256"]),
            "mpi.library_version": str(ident["mpi_library_version"]),
            "mpi.library_sha256": str(ident["mpi_library_sha256"]),
            "fftw.available": "true" if ident["fftw_available"] else "false",
            "fftw.f64_version": str(ident["fftw_f64_version"]),
            "fftw.f64_sha256": str(ident["fftw_f64_sha256"]),
            "fftw.f32_version": str(ident["fftw_f32_version"]),
            "fftw.f32_sha256": str(ident["fftw_f32_sha256"]),
        }
        if "build_measured_api" in ident or "build.measured_api" in binfo_kv:
            expected_binfo["build.measured_api"] = ident.get("build_measured_api")
        for k, want_v in expected_binfo.items():
            if binfo_kv.get(k) != want_v:
                sys.exit(
                    f"ERROR: runtime drift between timed binary-info.txt ({k}={binfo_kv.get(k)!r}) "
                    f"and current gate binary ({want_v!r})"
                )
        if "t0_baseline_run" in ident:
            if (
                binfo_kv.get("t0.baseline_run") != ident["t0_baseline_run"]
                or binfo_kv.get("t0.baseline_evidence_sha256")
                != ident["t0_baseline_evidence_sha256"]
                or binfo_kv.get("t0.registration_commit") != ident.get("t0_registration_commit")
            ):
                sys.exit(
                    "ERROR: binary-info.txt t0.* fields do not match pbench-launch info"
                )

    merged_cells: dict[str, dict] = {}
    gates_guard_logs: list[str] = []
    staged_guard_logs: dict[str, str] = {}
    observed_cpu_sets: dict[str, str] = {}
    pinned_script = root / "benchmarks" / "scripts" / "pinned.sh"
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
                    base_cmd = [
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
                    if pinned_cpu_sets is not None:
                        cset = pinned_cpu_sets.get(str(threads))
                        if not cset:
                            sys.exit(
                                f"ERROR: run.yaml threads.cpu_sets missing budget {threads!r}"
                            )
                        full_cmd = [str(pinned_script), cset, "--", *base_cmd]
                        pinned_env = {
                            **os.environ,
                            "PINNED_IDLE_SECONDS": "3",
                            "PINNED_MAX_BUSY": "0.05",
                        }
                        proc = subprocess.run(
                            full_cmd, capture_output=True, text=True, env=pinned_env
                        )
                        gname = f"gates-{pop['regime']}-{threads}t.guard"
                        assert run_dir_path is not None
                        staged_guard_logs[gname] = proc.stderr
                        gates_guard_logs.append(gname)
                        if proc.returncode != 0:
                            sys.exit(
                                f"ERROR: pinned gate collection failed (exit {proc.returncode}) for "
                                f"{pop['regime']} {threads}t:\n{proc.stderr}"
                            )
                    else:
                        subprocess.run(base_cmd, check=True)
                    part = json.loads(part_path.read_text(encoding="utf-8"))
                    if "library_commit" in part and part.get("library_commit") != library_commit:
                        sys.exit(
                            f"ERROR: raw gate JSON library_commit={part.get('library_commit')!r} != "
                            f"expected {library_commit!r}"
                        )
                    if "library_dirty" in part and part.get("library_dirty") is not bool(
                        ident["library_dirty"]
                    ):
                        sys.exit(
                            f"ERROR: raw gate JSON library_dirty={part.get('library_dirty')!r} != "
                            f"expected {bool(ident['library_dirty'])!r}"
                        )
                    obs_cpus = str(part.get("observed_cpus") or "")
                    tkey = str(threads)
                    prev_obs = observed_cpu_sets.get(tkey)
                    if prev_obs is not None and prev_obs != obs_cpus:
                        sys.exit(
                            f"ERROR: inconsistent observed_cpus for {threads}t across populations: "
                            f"{prev_obs!r} vs {obs_cpus!r}"
                        )
                    observed_cpu_sets[tkey] = obs_cpus
                    if pinned_cpu_sets is not None:
                        want_cset = pinned_cpu_sets[tkey]
                        try:
                            if parse_cpu_list(obs_cpus) != parse_cpu_list(want_cset):
                                sys.exit(
                                    f"ERROR: effective Cpus_allowed_list={obs_cpus!r} for "
                                    f"{pop['regime']} {threads}t does not match declared cpu_set={want_cset!r}"
                                )
                        except ValueError as exc:
                            sys.exit(
                                f"ERROR: invalid observed/declared CPU set for {pop['regime']} {threads}t: {exc}"
                            )
                    for cell_key, metrics in (part.get("cells") or {}).items():
                        if cell_key in merged_cells:
                            sys.exit(f"ERROR: duplicate gate cell {cell_key!r}")
                        merged_cells[cell_key] = metrics

    _, suite_sha_after, _ = load_suite(root, args.suite_id)
    if suite_sha_after != suite_sha256:
        sys.exit(
            f"ERROR: suite file changed during gate collection ({suite_sha256} -> {suite_sha_after})"
        )
    if recorded_harness_commit is not None and checker_mod is not None:
        verify_clean_matching_measurement_harness(
            root, checker_mod, recorded_harness_commit, "post-gate"
        )
    gate_host_after = collect_live_host_state()
    cpu_policies_after = (
        collect_measured_cpu_policies(measured_cpus) if measured_cpus else {}
    )
    if manifest_host is not None:
        validate_gate_host_against_manifest(gate_host_after, manifest_host)
        validate_required_cpu_policies("live post-gate", cpu_policies_after, measured_cpus)
        if gate_host_after != gate_host_before:
            sys.exit(
                f"ERROR: live host/power state changed during gate collection: "
                f"before={gate_host_before!r} vs after={gate_host_after!r}"
            )
        if cpu_policies_after != cpu_policies_before:
            sys.exit(
                f"ERROR: measured CPU frequency policy changed during gate collection: "
                f"before={cpu_policies_before!r} vs after={cpu_policies_after!r}"
            )
        if timed_cpu_policies is not None and cpu_policies_after != timed_cpu_policies:
            sys.exit(
                f"ERROR: measured CPU frequency policy drifted from timed run: "
                f"timed={timed_cpu_policies!r} vs after={cpu_policies_after!r}"
            )

    payload = {
        "schema_version": 1,
        "suite_id": args.suite_id,
        "suite_sha256": suite_sha256,
        **ident,
        "host": gate_host_after,
        "measured_cpu_policies": cpu_policies_after,
        "pinned": pinned_cpu_sets is not None,
        "cpu_sets": pinned_cpu_sets or {},
        "observed_cpu_sets": observed_cpu_sets,
        "guard_logs": sorted(set(gates_guard_logs)),
        "binary_sha256": binary_sha256,
        "pbench_elf_sha256": pbench_elf_sha256,
        "resolved_lock_sha256": resolved_lock_sha256,
        "cells": merged_cells,
    }
    payload_bytes = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    commit_entries: list[tuple[pathlib.Path, bytes, int]] = []
    if run_dir_path is not None:
        is_reg_ry, _ = _is_reg_dev_ino(
            run_dir_path / "run.yaml", dir_fd=pinned_dir_fd
        )
        if not run_dir_path.is_dir() or not is_reg_ry:
            sys.exit(
                f"ERROR: run directory {run_dir_path} missing or disqualified before gate commit"
            )
        commit_entries.append((run_dir_path / "pbench-launch", binary_bytes, 0o755))
        commit_entries.append(
            (
                run_dir_path / "Cargo.lock.resolved",
                lock_bytes,
                0o644,
            )
        )
        commit_entries.append((run_dir_path / "suite.yaml", suite_raw_bytes, 0o644))
        for gname, gcontent in sorted(staged_guard_logs.items()):
            commit_entries.append((run_dir_path / gname, gcontent.encode("utf-8"), 0o644))
    commit_entries.append((out_path, payload_bytes, 0o644))
    if callable(pre_commit_check):
        pre_commit_check()
    if run_dir_path is not None:
        for req_name, exp_txt in (
            ("run.yaml", preloaded_raw_m_txt),
            ("cpu-policies.json", preloaded_cpu_pol_txt),
            ("binary-info.txt", preloaded_binfo_txt),
        ):
            if exp_txt is not None:
                try:
                    cur_txt = _read_regular_file_utf8_strict(
                        run_dir_path / req_name, dir_fd=pinned_dir_fd
                    )
                except (OSError, UnicodeDecodeError) as exc:
                    sys.exit(
                        f"ERROR: {run_dir_path / req_name} missing or unreadable before gate commit: {exc}"
                    )
                if cur_txt != exp_txt:
                    sys.exit(
                        f"ERROR: {run_dir_path / req_name} changed concurrently during gate collection; refusing gate commit"
                    )
        if preloaded_t0_pin_txt is not None:
            try:
                cur_pin_txt = _read_regular_file_utf8_strict(
                    run_dir_path / "t0_baseline.txt", dir_fd=pinned_dir_fd
                )
            except (OSError, UnicodeDecodeError) as exc:
                sys.exit(
                    f"ERROR: {run_dir_path / 't0_baseline.txt'} missing or unreadable before gate commit: {exc}"
                )
            if cur_pin_txt != preloaded_t0_pin_txt:
                sys.exit(
                    f"ERROR: {run_dir_path / 't0_baseline.txt'} changed concurrently during gate collection; refusing gate commit"
                )
        elif _lstat_dev_ino(run_dir_path / "t0_baseline.txt", dir_fd=pinned_dir_fd) is not None:
            sys.exit(
                f"ERROR: unexpected {run_dir_path / 't0_baseline.txt'} appeared during T0 gate collection; refusing gate commit"
            )
    expected_evidence: dict[str, str | None] | None = None
    if run_dir_path is not None:
        expected_evidence = {
            "run.yaml": preloaded_raw_m_txt,
            "cpu-policies.json": preloaded_cpu_pol_txt,
            "binary-info.txt": preloaded_binfo_txt,
            "t0_baseline.txt": preloaded_t0_pin_txt,
        }
    commit_new_files_transaction(
        commit_entries,
        txn_dir=run_dir_path,
        pinned_dir_fd=pinned_dir_fd,
        expected_evidence_files=expected_evidence,
        final_pre_commit_check=pre_commit_check,
    )
    print(f"recorded {len(merged_cells)} gate cell(s) for {library_commit[:12]} to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
