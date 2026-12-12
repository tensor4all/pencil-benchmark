#!/usr/bin/env python3
"""Self-check a recorded `T0` baseline directory and register it in `benchmarks/t0-gates.yaml`.

Run this in the `T0` baseline recording PR before landing `T0` on `main`, so candidate pull
requests validate against the pre-committed `active_t0_baselines` entry on `origin/main`.
Concurrent invocations are serialized via `target/pin_active_t0.lock` and `<t0-run-dir>` `LOCK_EX`.
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import fcntl
import importlib.util
import os
import pathlib
import secrets
import signal
import stat
import sys

import yaml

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
    root: pathlib.Path | None = None,
    checker=None,
) -> tuple[int, int, str, bool]:
    """Create and open a private `0700` per-invocation CAS scratch directory on the same
    filesystem as `target_dfd` (under `root / 'target' / '.cas'` when on the same `st_dev`),
    so staging/displaced slots never reside inside `benchmarks/`."""
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    target_dev = int(os.fstat(target_dfd).st_dev)
    cas_name = f"txn.{os.getpid()}.{secrets.token_hex(16)}"
    if root is not None and checker is not None:
        raw_tdir = root / "target"
        checker.reject_symlinks_along_path(raw_tdir, stop_at=root.parent)
        raw_tdir.mkdir(parents=True, exist_ok=True)
        raw_cas_root = raw_tdir / ".cas"
        checker.reject_symlinks_along_path(raw_cas_root, stop_at=root.parent)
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


def _replace_active_t0_block(text: str, active: dict) -> str:
    """Replace only the top-level `active_t0_baselines` block, so the file's comments survive."""
    block = yaml.safe_dump({"active_t0_baselines": active}, sort_keys=False)
    lines = text.splitlines(keepends=True)
    start = next((i for i, ln in enumerate(lines) if ln.startswith("active_t0_baselines:")), None)
    if start is None:
        return text + ("" if text.endswith("\n") or not text else "\n") + block
    end = start + 1
    # The block runs to the next column-0 line (key or comment); trailing blank lines stay.
    while end < len(lines) and (not lines[end].strip() or lines[end][0] in " \t"):
        end += 1
    while end > start + 1 and not lines[end - 1].strip():
        end -= 1
    return "".join(lines[:start]) + block + "".join(lines[end:])


def load_checker(root: pathlib.Path):
    spec = importlib.util.spec_from_file_location(
        "check_t0_gates", root / "scripts" / "check_t0_gates.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _acquire_pin_lock(root: pathlib.Path, checker) -> int:
    target_dir = root / "target"
    checker.reject_symlinks_along_path(target_dir, stop_at=root.parent)
    target_dir.mkdir(parents=True, exist_ok=True)
    lock_path = target_dir / "pin_active_t0.lock"
    checker.reject_symlinks_along_path(lock_path, stop_at=root.parent)
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    lfd = os.open(str(lock_path), flags, 0o644)
    try:
        st = os.fstat(lfd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, f"non-regular pin lock file: {lock_path}")
        fcntl.flock(lfd, fcntl.LOCK_EX)
        return lfd
    except BaseException:
        os.close(lfd)
        raise


def _read_regular_with_stat_at_dfd(
    dfd: int, name: str
) -> tuple[bytes, tuple[int, int]]:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    fd = os.open(name, flags, dir_fd=dfd)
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


def _preserve_slot_to_target_at_dfd(
    cas_dfd: int,
    slot_name: str,
    target_dfd: int,
    sbname: str,
    owned_states: set[tuple[bytes, tuple[int, int]]],
) -> None:
    try:
        os.stat(slot_name, dir_fd=cas_dfd, follow_symlinks=False)
    except OSError:
        return
    if _try_leased_match_and_unlink_at_dfd(cas_dfd, slot_name, owned_states):
        return
    pres_name = f"{sbname}.preserved-external.{os.getpid()}.{secrets.token_hex(4)}"
    try:
        _renameat2_dfd(
            cas_dfd, slot_name, target_dfd, pres_name, _RENAME_NOREPLACE
        )
    except OSError:
        pass


def _t0_snapshot_matches_live_disk(
    checker,
    raw_t0_abs: pathlib.Path,
    t0_dir: pathlib.Path,
    expected_t0_di: tuple[int, int],
    verified_t0_blobs: dict[str, bytes],
    verified_t0_opt_blobs: dict[str, bytes | None],
    expected_ev_sha: str,
) -> bool:
    try:
        checker.reject_symlinks_along_path(raw_t0_abs)
        checker.reject_symlinks_in_subtree(raw_t0_abs)
        lst = os.lstat(raw_t0_abs)
        if (int(lst.st_dev), int(lst.st_ino)) != expected_t0_di:
            return False
        for rel_name, exp_b in verified_t0_blobs.items():
            if checker._read_regular_bytes_nofollow(t0_dir / rel_name) != exp_b:
                return False
        for opt_name, exp_opt in verified_t0_opt_blobs.items():
            opt_p = t0_dir / opt_name
            if exp_opt is None:
                if os.path.lexists(opt_p):
                    return False
            elif checker._read_regular_bytes_nofollow(opt_p) != exp_opt:
                return False
        if checker.compute_t0_evidence_sha256(t0_dir) != expected_ev_sha:
            return False
    except (ValueError, OSError):
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("t0_run_dir", help="Path to recorded T0 run directory")
    ap.add_argument(
        "--gates",
        default="benchmarks/t0-gates.yaml",
        help="Path to benchmarks/t0-gates.yaml",
    )
    args = ap.parse_args(argv)

    raw_gates_yaml = pathlib.Path(args.gates)
    raw_t0_dir = pathlib.Path(args.t0_run_dir)
    if ".." in raw_t0_dir.parts or ".." in raw_gates_yaml.parts:
        print(
            "ERROR: '..' parent traversal is not permitted in pin_active_t0.py arguments",
            file=sys.stderr,
        )
        return 1
    raw_gates_abs = pathlib.Path(os.path.abspath(str(raw_gates_yaml)))
    raw_t0_abs = pathlib.Path(os.path.abspath(str(raw_t0_dir)))
    raw_root = raw_gates_abs.parent.parent
    checker = load_checker(raw_root.resolve())
    try:
        checker.reject_symlinks_along_path(raw_root)
        checker.reject_symlinks_along_path(raw_gates_abs, stop_at=raw_root.parent)
        checker.reject_symlinks_along_path(raw_t0_abs)
        if os.path.lexists(raw_t0_abs):
            if os.path.islink(raw_t0_abs) or not os.path.isdir(raw_t0_abs):
                raise ValueError(f"expected non-symlink T0 run directory: {raw_t0_dir}")
            checker.reject_symlinks_in_subtree(raw_t0_abs)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    root = raw_root.resolve()
    gates_yaml = raw_gates_abs.resolve()
    t0_dir = raw_t0_abs.resolve()

    try:
        lock_fd = _acquire_pin_lock(root, checker)
    except (ValueError, OSError) as exc:
        print(f"ERROR: failed to acquire pin lock in {root}: {exc}", file=sys.stderr)
        return 1
    t0_dir_fd: int | None = None
    gates_dfd: int | None = None
    try:
        try:
            t0_dir_fd = os.open(
                str(raw_t0_abs),
                os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0),
            )
            fcntl.flock(t0_dir_fd, fcntl.LOCK_EX)
            tfst = os.fstat(t0_dir_fd)
            t0_dir_di = (int(tfst.st_dev), int(tfst.st_ino))
            tlst = os.lstat(raw_t0_abs)
            if (int(tlst.st_dev), int(tlst.st_ino)) != t0_dir_di:
                print(
                    f"ERROR: T0 directory {raw_t0_abs} changed concurrently before pinning",
                    file=sys.stderr,
                )
                return 1

            gates_dfd = os.open(
                str(gates_yaml.parent),
                os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0),
            )
            initial_gates_bytes, initial_gates_di = _read_regular_with_stat_at_dfd(
                gates_dfd, gates_yaml.name
            )
            initial_manifest_bytes = checker._read_regular_bytes_nofollow(
                t0_dir / "run.yaml"
            )
            manifest = yaml.safe_load(
                initial_manifest_bytes.decode("utf-8", errors="strict")
            )
            cfg = yaml.safe_load(
                initial_gates_bytes.decode("utf-8", errors="strict")
            )
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            print(f"ERROR: unreadable or invalid T0/gates YAML: {exc}", file=sys.stderr)
            return 1
        if not isinstance(manifest, dict):
            print(f"ERROR: {t0_dir / 'run.yaml'}: expected YAML mapping", file=sys.stderr)
            return 1
        t0_sha, _, _ = checker.validate_gates_config(cfg, gates_yaml)
        if not checker.is_valid_t0_run_dir_name(raw_t0_abs.name):
            print(
                f"ERROR: T0 directory name {raw_t0_abs.name!r} must match ^[A-Za-z0-9._-]+$ "
                "so candidate launchers can embed PBENCH_PAIRED_T0_RUN",
                file=sys.stderr,
            )
            return 1
        profile = str(manifest.get("target_profile") or "")
        suite_id = str(manifest.get("suite_id") or "")
        if (
            not profile
            or not suite_id
            or "/" in profile
            or "\\" in profile
            or "/" in suite_id
            or "\\" in suite_id
            or profile in (".", "..")
            or suite_id in (".", "..")
        ):
            print(
                f"ERROR: invalid target_profile={profile!r} or suite_id={suite_id!r} in {t0_dir / 'run.yaml'}",
                file=sys.stderr,
            )
            return 1
        raw_canonical_t0 = (
            raw_root / "data" / "results" / profile / suite_id / raw_t0_abs.name
        )
        try:
            checker.reject_symlinks_along_path(raw_canonical_t0, stop_at=raw_root.parent)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        expected_canonical_abs = pathlib.Path(os.path.abspath(str(raw_canonical_t0)))
        if raw_t0_abs != expected_canonical_abs or t0_dir != expected_canonical_abs:
            print(
                f"ERROR: T0 run directory {raw_t0_abs} must reside at canonical location "
                f"{expected_canonical_abs} before registering in active_t0_baselines",
                file=sys.stderr,
            )
            return 1

        lib_meta = manifest.get("library") or {}
        if lib_meta.get("commit") != t0_sha or lib_meta.get("dirty") is not False:
            print(
                f"ERROR: refusing to pin non-T0 or dirty run {t0_dir} in active_t0_baselines "
                f"(library={lib_meta!r}, expected clean baseline_commit={t0_sha})",
                file=sys.stderr,
            )
            return 1

        verified_t0_blobs: dict[str, bytes] = {}
        verified_t0_opt_blobs: dict[str, bytes | None] = {}
        code, lines = checker.evaluate(
            gates_yaml,
            t0_dir,
            t0_dir,
            t0_dir / "gates.json",
            t0_dir / "gates.json",
            repo_root=root,
            gates_config_override=cfg,
            out_baseline_blobs=verified_t0_blobs,
            out_baseline_optional_blobs=verified_t0_opt_blobs,
        )
        if code != 0:
            print(
                f"ERROR: T0 self-check failed on {t0_dir} (exit {code}):",
                file=sys.stderr,
            )
            for line in lines:
                print(f"  {line}", file=sys.stderr)
            return code
        if verified_t0_blobs.get("run.yaml") != initial_manifest_bytes:
            print(
                f"ERROR: {t0_dir / 'run.yaml'} changed concurrently during T0 self-check; refusing to pin",
                file=sys.stderr,
            )
            return 1

        ev_sha = checker.compute_t0_evidence_sha256(
            t0_dir, preloaded_blobs=verified_t0_blobs
        )
        if not _t0_snapshot_matches_live_disk(
            checker,
            raw_t0_abs,
            t0_dir,
            t0_dir_di,
            verified_t0_blobs,
            verified_t0_opt_blobs,
            ev_sha,
        ):
            print(
                f"ERROR: T0 evidence under {t0_dir} mutated on disk after self-check; refusing to register stale digest",
                file=sys.stderr,
            )
            return 1

        active = dict(cfg.get("active_t0_baselines") or {})
        prof_map = dict(active.get(profile) or {})
        prof_map[suite_id] = {"run": t0_dir.name, "evidence_sha256": ev_sha}
        active[profile] = prof_map
        cfg["active_t0_baselines"] = active
        rendered_gates = _replace_active_t0_block(
            initial_gates_bytes.decode("utf-8"), active
        ).encode("utf-8")
        if yaml.safe_load(rendered_gates) != cfg:
            print(
                f"ERROR: rewriting active_t0_baselines in {gates_yaml} would change other settings; refusing to pin",
                file=sys.stderr,
            )
            return 1

        tmp_name = "gates.tmp"
        bak_name = "gates.bak"
        tmp_di: tuple[int, int] | None = None
        bak_di: tuple[int, int] | None = None
        tmp_consumed = False
        bak_consumed = False
        try:
            cas_dfd, cas_parent_dfd, cas_dirname, close_cas_parent = (
                _open_private_cas_dir(gates_dfd, root, checker)
            )
        except (ValueError, OSError) as exc:
            print(f"ERROR: failed to create CAS staging directory: {exc}", file=sys.stderr)
            return 1
        try:
            checker.reject_symlinks_along_path(raw_gates_abs, stop_at=raw_root.parent)
            for st_name, st_payload in (
                (tmp_name, rendered_gates),
                (bak_name, initial_gates_bytes),
            ):
                tfd = os.open(
                    st_name,
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | getattr(os, "O_NOFOLLOW", 0),
                    0o644,
                    dir_fd=cas_dfd,
                )
                closed = False
                try:
                    view = memoryview(st_payload)
                    while view:
                        w = os.write(tfd, view)
                        if w <= 0:
                            raise OSError(errno.EIO, f"short write to {st_name}")
                        view = view[w:]
                    os.fsync(tfd)
                    tst = os.fstat(tfd)
                    cur_di = (int(tst.st_dev), int(tst.st_ino))
                    if st_name == tmp_name:
                        tmp_di = cur_di
                    else:
                        bak_di = cur_di
                    os.close(tfd)
                    closed = True
                except BaseException:
                    if not closed:
                        try:
                            os.close(tfd)
                        except OSError:
                            pass
                    try:
                        os.unlink(st_name, dir_fd=cas_dfd)
                    except OSError:
                        pass
                    raise

            assert tmp_di is not None and bak_di is not None
            _renameat2_dfd(
                cas_dfd, tmp_name, gates_dfd, gates_yaml.name, _RENAME_EXCHANGE
            )
            tmp_consumed = True
            if not _try_leased_match_and_unlink_at_dfd(
                cas_dfd, tmp_name, {(initial_gates_bytes, initial_gates_di)}
            ):
                # Concurrent uncoordinated edit, open writer FD, or symlink/FIFO swap on t0-gates.yaml:
                # revert immediately unless an even newer external entry arrived at gates_yaml.name.
                owned_tmp = {(rendered_gates, tmp_di)}
                try:
                    _renameat2_dfd(
                        cas_dfd, tmp_name, gates_dfd, gates_yaml.name, _RENAME_EXCHANGE
                    )
                    if not _try_leased_match_and_unlink_at_dfd(
                        cas_dfd, tmp_name, owned_tmp
                    ):
                        after_rev = None
                        try:
                            after_rev = _read_regular_with_stat_at_dfd(
                                cas_dfd, tmp_name
                            )
                        except OSError:
                            after_rev = None
                        if after_rev != (rendered_gates, tmp_di):
                            _renameat2_dfd(
                                cas_dfd,
                                tmp_name,
                                gates_dfd,
                                gates_yaml.name,
                                _RENAME_EXCHANGE,
                            )
                except OSError:
                    pass
                _preserve_slot_to_target_at_dfd(
                    cas_dfd, tmp_name, gates_dfd, gates_yaml.name, owned_tmp
                )
                print(
                    f"ERROR: {gates_yaml} changed concurrently or has an open writer during T0 self-check; refusing overwrite",
                    file=sys.stderr,
                )
                return 1

            # Re-confirm T0 directory on disk still matches the registered digest right after
            # updating t0-gates.yaml; roll back t0-gates.yaml via bak_name if T0 mutated.
            if not _t0_snapshot_matches_live_disk(
                checker,
                raw_t0_abs,
                t0_dir,
                t0_dir_di,
                verified_t0_blobs,
                verified_t0_opt_blobs,
                ev_sha,
            ):
                owned_rb = {(rendered_gates, tmp_di), (initial_gates_bytes, bak_di)}
                rolled_back_ok = True
                try:
                    _renameat2_dfd(
                        cas_dfd, bak_name, gates_dfd, gates_yaml.name, _RENAME_EXCHANGE
                    )
                    bak_consumed = True
                    if not _try_leased_match_and_unlink_at_dfd(
                        cas_dfd, bak_name, {(rendered_gates, tmp_di)}
                    ):
                        displaced_rb = None
                        try:
                            displaced_rb = _read_regular_with_stat_at_dfd(
                                cas_dfd, bak_name
                            )
                        except OSError:
                            displaced_rb = None
                        if displaced_rb == (rendered_gates, tmp_di):
                            # Our rejected registration was untouched on disk (e.g. an external
                            # writer opened tmp_di without writing yet): keep initial_gates_bytes
                            # rolled back at gates_yaml.name and preserve tmp_di below.
                            _preserve_slot_to_target_at_dfd(
                                cas_dfd,
                                bak_name,
                                gates_dfd,
                                gates_yaml.name,
                                {(rendered_gates, tmp_di)},
                            )
                        else:
                            # Genuine concurrent external edit superseded gates_yaml.name:
                            # restore the external edit onto gates_yaml.name.
                            rolled_back_ok = False
                            _renameat2_dfd(
                                cas_dfd,
                                bak_name,
                                gates_dfd,
                                gates_yaml.name,
                                _RENAME_EXCHANGE,
                            )
                            if not _try_leased_match_and_unlink_at_dfd(
                                cas_dfd, bak_name, owned_rb
                            ):
                                after_rb2 = None
                                try:
                                    after_rb2 = _read_regular_with_stat_at_dfd(
                                        cas_dfd, bak_name
                                    )
                                except OSError:
                                    after_rb2 = None
                                if after_rb2 not in owned_rb:
                                    _renameat2_dfd(
                                        cas_dfd,
                                        bak_name,
                                        gates_dfd,
                                        gates_yaml.name,
                                        _RENAME_EXCHANGE,
                                    )
                            _preserve_slot_to_target_at_dfd(
                                cas_dfd, bak_name, gates_dfd, gates_yaml.name, owned_rb
                            )
                except OSError:
                    rolled_back_ok = False
                status_note = (
                    f"rolled back {gates_yaml}"
                    if rolled_back_ok
                    else f"external modification superseded {gates_yaml}"
                )
                print(
                    f"ERROR: T0 evidence under {t0_dir} mutated during registration; {status_note}",
                    file=sys.stderr,
                )
                return 1

            # Final pre-commit check on benchmarks/t0-gates.yaml itself: verify parent
            # directory identity and that our registered (rendered_gates, tmp_di) is still live.
            checker.reject_symlinks_along_path(raw_gates_abs, stop_at=raw_root.parent)
            gates_parent_lst = os.lstat(raw_gates_abs.parent)
            gates_dfd_st = os.fstat(gates_dfd)
            if (
                int(gates_parent_lst.st_dev),
                int(gates_parent_lst.st_ino),
            ) != (
                int(gates_dfd_st.st_dev),
                int(gates_dfd_st.st_ino),
            ):
                print(
                    f"ERROR: {raw_gates_abs.parent} directory was replaced concurrently during registration",
                    file=sys.stderr,
                )
                return 1
            final_gates_state = _read_regular_with_stat_at_dfd(
                gates_dfd, gates_yaml.name
            )
            if final_gates_state != (rendered_gates, tmp_di):
                print(
                    f"ERROR: {gates_yaml} was overwritten concurrently before registration completed",
                    file=sys.stderr,
                )
                return 1
        except (ValueError, OSError) as exc:
            print(f"ERROR: failed to update {gates_yaml}: {exc}", file=sys.stderr)
            return 1
        finally:
            if not tmp_consumed and tmp_di is not None:
                _preserve_slot_to_target_at_dfd(
                    cas_dfd,
                    tmp_name,
                    gates_dfd,
                    gates_yaml.name,
                    {(rendered_gates, tmp_di)},
                )
            if not bak_consumed and bak_di is not None:
                _preserve_slot_to_target_at_dfd(
                    cas_dfd,
                    bak_name,
                    gates_dfd,
                    gates_yaml.name,
                    {(initial_gates_bytes, bak_di)},
                )
            _close_private_cas_dir(
                cas_dfd, cas_parent_dfd, cas_dirname, close_cas_parent
            )

        print(
            f"pinned active_t0_baselines.{profile}.{suite_id} -> {t0_dir.name} ({ev_sha[:12]})"
        )
        return 0
    finally:
        if gates_dfd is not None:
            os.close(gates_dfd)
        if t0_dir_fd is not None:
            try:
                fcntl.flock(t0_dir_fd, fcntl.LOCK_UN)
            finally:
                os.close(t0_dir_fd)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


if __name__ == "__main__":
    sys.exit(main())
