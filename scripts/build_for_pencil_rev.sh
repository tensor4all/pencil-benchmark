#!/usr/bin/env bash
# Build `pbench` linked by path against the named `pencil-rs` checkout, into a target
# directory keyed by that checkout's commit, and install `pbench` + `pbench-launch` into BIN_DIR.
#
#   build_for_pencil_rev.sh <pencil-rs-dir> <out-var-file> [bin...]
#
# Writes shell assignments to <out-var-file>:
#   PENCIL_REV, PENCIL_DIRTY, PENCIL_DIR, BUILD_FEATURES, BIN_DIR
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd -P)"
PENCIL_DIR="$(cd "${1:?pencil-rs checkout required}" && pwd -P)"
OUT_FILE="$(python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "${2:?output variable file required}")"
shift 2
BINS=("$@")
[[ ${#BINS[@]} -gt 0 ]] || BINS=(pbench-launch)
cd "$PROJECT_DIR"

[[ -d "$PENCIL_DIR/.git" && -f "$PENCIL_DIR/crates/pencil-fft/Cargo.toml" ]] || {
    echo "ERROR: $PENCIL_DIR is not a pencil-rs git checkout" >&2; exit 1; }
[[ -f "$PENCIL_DIR/Cargo.lock" ]] || {
    echo "ERROR: missing $PENCIL_DIR/Cargo.lock (pinned lockfile required for reproducible build)" >&2; exit 1; }
[[ -f "$PROJECT_DIR/Cargo.toml" && -f "$PROJECT_DIR/pbench/Cargo.toml" ]] || {
    echo "ERROR: $PROJECT_DIR/pbench/Cargo.toml not found" >&2; exit 1; }

rev="$(git -C "$PENCIL_DIR" rev-parse HEAD)"
dirty=false
[[ -z "$(git -C "$PENCIL_DIR" status --porcelain --untracked-files=no)" ]] || dirty=true
suffix=""; [[ $dirty == true ]] && suffix="-dirty"
target="$PROJECT_DIR/target/pencil-rev/${rev:0:12}${suffix}"
profile="${BENCH_BUILD_PROFILE:-release}"
if [[ "$profile" != release && "${PBENCH_ALLOW_NONRELEASE:-0}" != 1 ]]; then
    echo "ERROR: BENCH_BUILD_PROFILE=$profile is not permitted for benchmark builds (set PBENCH_ALLOW_NONRELEASE=1 only for local smoke tests)" >&2
    exit 1
fi

paired_t0_run="${PBENCH_PAIRED_T0_RUN:-}"
paired_t0_sha="${PBENCH_PAIRED_T0_SHA256:-}"
paired_t0_reg="${PBENCH_PAIRED_T0_REG_COMMIT:-}"
if [[ -n "$paired_t0_run" || -n "$paired_t0_sha" || -n "$paired_t0_reg" ]]; then
    if [[ -z "$paired_t0_run" || "$paired_t0_run" == "." || "$paired_t0_run" == ".." || ! "$paired_t0_run" =~ ^[A-Za-z0-9._-]+$ || ! "$paired_t0_sha" =~ ^[0-9a-f]{64}$ ]]; then
        echo "ERROR: invalid PBENCH_PAIRED_T0_RUN='$paired_t0_run' or PBENCH_PAIRED_T0_SHA256='$paired_t0_sha'" >&2
        exit 1
    fi
    if [[ -n "$paired_t0_reg" && ! "$paired_t0_reg" =~ ^[0-9a-f]{40}$ ]]; then
        echo "ERROR: invalid PBENCH_PAIRED_T0_REG_COMMIT='$paired_t0_reg'" >&2
        exit 1
    fi
fi

profile_flag=(); subdir=debug
if [[ "$profile" == release ]]; then
    profile_flag=(--release); subdir=release
elif [[ "$profile" == ci ]]; then
    profile_flag=(--profile ci); subdir=ci
fi

FEATURES="${BENCH_FEATURES:-}"
feature_flag=(); [[ -n "$FEATURES" ]] && feature_flag=(--features "$FEATURES")

# Stage the harness with the measured checkout's lockfile so the build does not
# rewrite the committed Cargo.lock.
mkdir -p "$PROJECT_DIR/target"
ws_dir="$(mktemp -d "$PROJECT_DIR/target/pbench-stage.XXXXXX")"
meta_file="$(mktemp)"
patch_file="$(mktemp --suffix=.toml)"
codegen_env_file="$(mktemp)"
cleanup() { rm -rf "$ws_dir"; rm -f "$meta_file" "$patch_file" "$codegen_env_file"; }
trap cleanup EXIT
cp "$PROJECT_DIR/Cargo.toml" "$ws_dir/Cargo.toml"
mkdir -p "$ws_dir/pbench"
cp "$PROJECT_DIR/pbench/Cargo.toml" "$ws_dir/pbench/Cargo.toml"
cp "$PROJECT_DIR/pbench/build.rs" "$ws_dir/pbench/build.rs"
cp -R "$PROJECT_DIR/pbench/src" "$ws_dir/pbench/src"
cp "$PENCIL_DIR/Cargo.lock" "$ws_dir/Cargo.lock"

measured_api="$(python3 - "$PENCIL_DIR" "$ws_dir/pbench/Cargo.toml" <<'PY'
import json, pathlib, re, sys, tomllib

pdir = pathlib.Path(sys.argv[1]).resolve()
manifest = pathlib.Path(sys.argv[2])

CRATES = ("tenferro-fft", "tenferro-cpu", "tenferro-tensor")
fft_toml = pdir / "crates" / "pencil-fft" / "Cargo.toml"
declared = tomllib.loads(fft_toml.read_text(encoding="utf-8")).get("dependencies") or {}
present = [name for name in CRATES if name in declared]
if not present:
    print("t0-local")
    raise SystemExit(0)
if len(present) != len(CRATES):
    sys.exit(
        f"ERROR: {fft_toml} declares only {present} of {list(CRATES)}; a partial tenferro "
        "c2c_nd_inplace ABI is refused instead of silently falling back"
    )
want_fields = {"git", "rev", "default-features", "optional"}
sources = set()
for name in CRATES:
    spec = declared[name]
    if (
        not isinstance(spec, dict)
        or set(spec) != want_fields
        or spec["optional"] is not True
        or spec["default-features"] is not False
        or not isinstance(spec["git"], str)
        or not isinstance(spec["rev"], str)
        or not re.fullmatch(r"[0-9a-f]{40}", spec["rev"])
    ):
        sys.exit(f"ERROR: unsupported tenferro declaration in {fft_toml}: {name} = {spec!r}")
    sources.add((spec["git"], spec["rev"]))
if len(sources) != 1:
    sys.exit(f"ERROR: {fft_toml} tenferro declarations disagree on source/rev: {sorted(sources)!r}")
git, rev = sources.pop()

legacy = "pencil-fftw" in declared
packages = tomllib.loads((pdir / "Cargo.lock").read_text(encoding="utf-8"))["package"]
if (legacy != (pdir / "crates/pencil-fftw/Cargo.toml").is_file()
        or legacy != any(pkg["name"] == "pencil-fftw" for pkg in packages)):
    sys.exit(f"ERROR: {pdir} pencil-fftw dependency, crate and Cargo.lock disagree")

staged_text = manifest.read_text(encoding="utf-8")
expected = tomllib.loads(staged_text)
if not legacy:
    del expected["dependencies"]["pencil-fftw"]
    staged_text = re.sub(r"^pencil-fftw\s*=.*$", "", staged_text, flags=re.MULTILINE)
appended = "".join(
    f'{name} = {{ git = {json.dumps(git)}, rev = "{rev}", default-features = false }}\n' for name in CRATES
)
manifest.write_text(staged_text.rstrip("\n") + "\n" + appended, encoding="utf-8")
for name in CRATES:
    expected["dependencies"][name] = {"git": git, "rev": rev, "default-features": False}
if tomllib.loads(manifest.read_text(encoding="utf-8")) != expected:
    sys.exit(f"ERROR: staged {manifest} does not match the measured dependencies")
print("tenferro" if legacy else "tenferro-e2")
PY
)"

python3 - "$PENCIL_DIR" "$patch_file" <<'PY'
import json, pathlib, sys, tomllib

pdir = pathlib.Path(sys.argv[1]).resolve()
out_path = pathlib.Path(sys.argv[2])

sources = [pdir / "Cargo.toml"]
if (pdir / ".cargo" / "config").is_file():
    sources.append(pdir / ".cargo" / "config")
elif (pdir / ".cargo" / "config.toml").is_file():
    sources.append(pdir / ".cargo" / "config.toml")

merged: dict[str, dict[str, dict[str, object]]] = {}
for src in sources:
    doc = tomllib.loads(src.read_text(encoding="utf-8"))
    for registry, crates in (doc.get("patch") or {}).items():
        reg_map = merged.setdefault(registry, {})
        for cname, spec in (crates or {}).items():
            if isinstance(spec, str):
                cfg: dict[str, object] = {"version": spec}
            elif isinstance(spec, dict):
                cfg = dict(spec)
            else:
                sys.exit(f"ERROR: unsupported [patch.{registry}.{cname}] entry in {src}: {spec!r}")
            if "path" in cfg:
                cfg["path"] = str((pdir / str(cfg["path"])).resolve())
            reg_map[cname] = cfg

t4a_reg = merged.setdefault("https://github.com/tensor4all/pencil-rs", {})
t4a_reg["pencil-array"] = {"path": str((pdir / "crates" / "pencil-array").resolve())}
t4a_reg["pencil-fft"] = {"path": str((pdir / "crates" / "pencil-fft").resolve())}
if (pdir / "crates" / "pencil-fftw" / "Cargo.toml").is_file():
    t4a_reg["pencil-fftw"] = {"path": str((pdir / "crates" / "pencil-fftw").resolve())}

def toml_str(s: str) -> str:
    esc = {
        "\\": "\\\\",
        '"': '\\"',
        "\b": "\\b",
        "\t": "\\t",
        "\n": "\\n",
        "\f": "\\f",
        "\r": "\\r",
    }
    out = ['"']
    for ch in s:
        if ch in esc:
            out.append(esc[ch])
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)

def toml_val(v: object) -> str:
    if isinstance(v, str):
        return toml_str(v)
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not (v == v and abs(v) != float("inf")):
            sys.exit(f"ERROR: non-finite float in TOML patch field: {v!r}")
        return repr(v)
    if isinstance(v, list):
        return "[" + ", ".join(toml_val(x) for x in v) + "]"
    sys.exit(f"ERROR: unsupported TOML patch field value {v!r}")

lines = ["[patch]"]
for registry, crates in sorted(merged.items()):
    lines.append(f"[patch.{toml_str(registry)}]")
    for cname, cfg in sorted(crates.items()):
        fields = ", ".join(f"{toml_str(k)} = {toml_val(v)}" for k, v in sorted(cfg.items()))
        lines.append(f"{toml_str(cname)} = {{ {fields} }}")
rendered = "\n".join(lines) + "\n"
tomllib.loads(rendered)
out_path.write_text(rendered, encoding="utf-8")
PY

PATCH_ARGS=(--config "$patch_file")

# Auto-detect GCC clang headers when BINDGEN_EXTRA_CLANG_ARGS is unset on Linux hosts.
if [[ -z "${BINDGEN_EXTRA_CLANG_ARGS:-}" ]] && command -v gcc >/dev/null 2>&1; then
    gcc_inc="$(gcc -print-file-name=include 2>/dev/null || true)"
    if [[ -n "$gcc_inc" && -d "$gcc_inc" ]]; then
        export BINDGEN_EXTRA_CLANG_ARGS="-I$gcc_inc"
    fi
fi

rustc_ver="$(rustc -V)"

python3 - "$ws_dir" "$PENCIL_DIR" "$profile" "$FEATURES" "$codegen_env_file" "$patch_file" <<'PY'
import hashlib, json, os, pathlib, re, shlex, subprocess, sys, tomllib

proj_dir = pathlib.Path(sys.argv[1]).resolve()
pencil_dir = pathlib.Path(sys.argv[2]).resolve()
profile_name = sys.argv[3]
features_raw = sys.argv[4]
out_env = pathlib.Path(sys.argv[5])
patch_toml_path = pathlib.Path(sys.argv[6])
allow_nonrelease = os.environ.get("PBENCH_ALLOW_NONRELEASE", "0") == "1"

forbidden_env_re = re.compile(
    r"^(?:"
    r"RUSTFLAGS|CARGO_ENCODED_RUSTFLAGS|RUSTDOCFLAGS|CARGO_ENCODED_RUSTDOCFLAGS|MIRIFLAGS|"
    r"RUSTC|RUSTC_WRAPPER|RUSTC_WORKSPACE_WRAPPER|"
    r"CARGO_PROFILE_.*|CARGO_BUILD_.*|CARGO_TARGET_.*|CARGO_ENV_.*"
    r")$"
)
c_toolchain_env_re = re.compile(
    r"^(?:"
    r"CFLAGS|CFLAGS_.*|TARGET_CFLAGS|CXXFLAGS|CXXFLAGS_.*|TARGET_CXXFLAGS|"
    r"CPPFLAGS|CPPFLAGS_.*|TARGET_CPPFLAGS|LDFLAGS|LDFLAGS_.*|TARGET_LDFLAGS|"
    r"ARFLAGS|ARFLAGS_.*|TARGET_ARFLAGS|"
    r"CC|CC_.*|TARGET_CC|CXX|CXX_.*|TARGET_CXX|AR|AR_.*|TARGET_AR|RANLIB|RANLIB_.*|TARGET_RANLIB|"
    r"BINDGEN_.*|LIBCLANG_.*|CLANG_.*|LLVM_CONFIG.*|"
    r"PKG_CONFIG|PKG_CONFIG_.*|CPATH|C_INCLUDE_PATH|CPLUS_INCLUDE_PATH|OBJC_INCLUDE_PATH|LIBRARY_PATH|"
    r"MPICC|MPICXX|MPIFC|MPIF77|MPIF90|MPI_.*|OMPI_.*|MPICH_.*|CRAY_MPICH_.*|I_MPI_.*|MSMPI_.*|"
    r"FFTW.*|HDF5_.*|CMAKE_.*"
    r")$"
)
valid_env_key_re = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
runtime_passthrough_keys = {
    "HOME",
    "USER",
    "LOGNAME",
    "TMPDIR",
    "CARGO_HOME",
    "RUSTUP_HOME",
}
toolchain_selector_keys = {
    "PATH",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "RUSTUP_TOOLCHAIN",
}
nonempty_forbidden: list[str] = []
clean_env: dict[str, str] = {"LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"}
for k, v in sorted(os.environ.items()):
    if forbidden_env_re.match(k):
        if v != "":
            nonempty_forbidden.append(k)
        continue
    if not valid_env_key_re.match(k) or "\x00" in v:
        continue
    if (
        k in toolchain_selector_keys
        or k in runtime_passthrough_keys
        or c_toolchain_env_re.match(k)
    ):
        clean_env[k] = v

if nonempty_forbidden and not allow_nonrelease:
    sys.exit(
        "ERROR: ambient Cargo/rustc codegen override environment variable(s) "
        f"{nonempty_forbidden} are forbidden for benchmark builds"
    )

cfg_candidates: list[pathlib.Path] = []
cur = proj_dir
while True:
    cfg_candidates.append(cur / ".cargo" / "config")
    cfg_candidates.append(cur / ".cargo" / "config.toml")
    if cur.parent == cur:
        break
    cur = cur.parent
cfg_candidates.append(pencil_dir / ".cargo" / "config")
cfg_candidates.append(pencil_dir / ".cargo" / "config.toml")
cargo_home = pathlib.Path(
    os.environ.get("CARGO_HOME") or (pathlib.Path.home() / ".cargo")
)
cfg_candidates.append(cargo_home / "config")
cfg_candidates.append(cargo_home / "config.toml")
cfg_candidates.append(pathlib.Path("/etc/cargo/config"))
cfg_candidates.append(pathlib.Path("/etc/cargo/config.toml"))

seen_cfgs: set[pathlib.Path] = set()
cfg_overrides: dict[str, object] = {}
codegen_build_keys = {
    "rustflags",
    "rustc",
    "rustc-wrapper",
    "rustc-workspace-wrapper",
    "target",
    "incremental",
    "pipelining",
}
for cand in cfg_candidates:
    if not cand.is_file():
        continue
    rcand = cand.resolve()
    if rcand in seen_cfgs:
        continue
    seen_cfgs.add(rcand)
    doc = tomllib.loads(rcand.read_text(encoding="utf-8"))
    uncond_bad = [k for k in ("include", "paths", "source") if k in doc]
    if uncond_bad:
        sys.exit(
            f"ERROR: Cargo config {rcand} defines codegen/profile/include override(s) "
            f"{uncond_bad}, which are unconditionally forbidden for benchmark builds"
        )
    found_here: dict[str, object] = {}
    if "profile" in doc:
        found_here["profile"] = doc["profile"]
    if "target" in doc:
        found_here["target"] = doc["target"]
    if "patch" in doc and rcand.parent.parent != pencil_dir:
        found_here["patch"] = doc["patch"]
    e_tbl = doc.get("env")
    if isinstance(e_tbl, dict) and e_tbl:
        pbench_keys = sorted(
            str(ek) for ek in e_tbl if str(ek).startswith("PBENCH_")
        )
        if pbench_keys:
            sys.exit(
                f"ERROR: Cargo config {rcand} defines reserved PBENCH_* [env] key(s) "
                f"{pbench_keys}, which are unconditionally forbidden"
            )
        found_here["env"] = dict(e_tbl)
    b_tbl = doc.get("build")
    if isinstance(b_tbl, dict):
        b_hit = {bk: bv for bk, bv in b_tbl.items() if bk in codegen_build_keys}
        if b_hit:
            found_here["build"] = b_hit
    if found_here:
        if not allow_nonrelease:
            sys.exit(
                f"ERROR: Cargo config {rcand} defines codegen/profile/include override(s) "
                f"{sorted(found_here)}, which are forbidden for benchmark builds"
            )
        cfg_key = (
            "$PENCIL_DIR/" + rcand.relative_to(pencil_dir).as_posix()
            if rcand.is_relative_to(pencil_dir)
            else str(rcand)
        )
        cfg_overrides[cfg_key] = found_here

ws_toml = tomllib.loads((proj_dir / "Cargo.toml").read_text(encoding="utf-8"))
ws_profiles = ws_toml.get("profile") or {}
eff_profile_tbl = ws_profiles.get(profile_name) or {}
feat_tokens = sorted(t for t in re.split(r"[,\s]+", features_raw.strip()) if t)
rustc_vv = subprocess.check_output(["rustc", "-vV"], text=True)

def _norm_pencil_paths(val: object) -> object:
    p_str = str(pencil_dir)
    p_pref = p_str + "/"
    if isinstance(val, str):
        if val == p_str:
            return "$PENCIL_DIR"
        if val.startswith(p_pref):
            return "$PENCIL_DIR/" + val[len(p_pref) :]
        return val
    if isinstance(val, list):
        return [_norm_pencil_paths(x) for x in val]
    if isinstance(val, dict):
        return {
            str(_norm_pencil_paths(k)): _norm_pencil_paths(v)
            for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))
        }
    return val

patch_doc = tomllib.loads(patch_toml_path.read_text(encoding="utf-8")).get("patch") or {}
norm_patch: dict[str, dict[str, dict[str, object]]] = {}
for reg_k, crates_m in sorted(patch_doc.items()):
    norm_crates: dict[str, dict[str, object]] = {}
    for c_k, c_spec in sorted((crates_m or {}).items()):
        c_copy = dict(c_spec)
        raw_p = c_copy.get("path")
        if isinstance(raw_p, str):
            res_p = pathlib.Path(raw_p).resolve()
            if res_p.is_relative_to(pencil_dir):
                c_copy["path"] = (
                    "$PENCIL_DIR/" + res_p.relative_to(pencil_dir).as_posix()
                )
        norm_crates[c_k] = _norm_pencil_paths(c_copy)  # type: ignore[assignment]
    norm_patch[reg_k] = norm_crates

pencil_patches = norm_patch["https://github.com/tensor4all/pencil-rs"]
generated_fftw_path = {"path": "$PENCIL_DIR/crates/pencil-fftw"}
if pencil_patches.get("pencil-fftw") == generated_fftw_path:
    del pencil_patches["pencil-fftw"]

hashed_build_env = {
    k: v for k, v in sorted(clean_env.items()) if k not in runtime_passthrough_keys
}
fingerprint_obj = {
    "build_env": hashed_build_env,
    "cargo_config_overrides": _norm_pencil_paths(cfg_overrides),
    "features": feat_tokens,
    "patch": norm_patch,
    "profile": profile_name,
    "rustc_vV": rustc_vv,
    "workspace_profile": eff_profile_tbl,
}
codegen_sha = hashlib.sha256(
    json.dumps(fingerprint_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()

lines = [f"CODEGEN_SHA={codegen_sha}"]
lines.append(
    "CLEAN_ENV_ARGS=("
    + " ".join(shlex.quote(f"{k}={v}") for k, v in sorted(clean_env.items()))
    + ")"
)
out_env.write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
# shellcheck disable=SC1090
source "$codegen_env_file"

env -i "${CLEAN_ENV_ARGS[@]}" \
    CARGO_TARGET_DIR="$target" \
    PBENCH_PENCIL_REV="$rev" PBENCH_PENCIL_DIRTY="$dirty" \
    PBENCH_BUILD_PROFILE="$profile" PBENCH_RUSTC_VERSION="$rustc_ver" \
    PBENCH_CODEGEN_SHA256="$CODEGEN_SHA" \
    PBENCH_MEASURED_API="$measured_api" \
    cargo build --manifest-path "$ws_dir/Cargo.toml" \
    ${profile_flag[@]+"${profile_flag[@]}"} -p pbench \
    ${feature_flag[@]+"${feature_flag[@]}"} "${PATCH_ARGS[@]}" --bin pbench >&2

# Verify that pencil-array and pencil-fft resolved to the named checkout path and that
# provider crate versions match $PENCIL_DIR/Cargo.lock.
env -i "${CLEAN_ENV_ARGS[@]}" CARGO_TARGET_DIR="$target" \
    cargo metadata --manifest-path "$ws_dir/Cargo.toml" --locked \
    ${feature_flag[@]+"${feature_flag[@]}"} --format-version 1 "${PATCH_ARGS[@]}" > "$meta_file"
python3 - "$PENCIL_DIR" "$meta_file" "$ws_dir/Cargo.lock" "$measured_api" <<'PY'
import json, pathlib, sys, tomllib
expected = pathlib.Path(sys.argv[1]).resolve()
meta = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
api = sys.argv[4]
required_ws = ["pencil-array", "pencil-fft"]
if (expected / "crates" / "pencil-fftw" / "Cargo.toml").is_file():
    required_ws.append("pencil-fftw")
seen_ws = set()
for pkg in meta["packages"]:
    if pkg["name"] in ("pencil-array", "pencil-fft", "pencil-fftw"):
        seen_ws.add(pkg["name"])
        mpath = pathlib.Path(pkg["manifest_path"]).resolve()
        if not str(mpath).startswith(str(expected) + "/"):
            sys.exit(f"ERROR: {pkg['name']} resolved to {mpath}, expected under {expected}")
missing_ws = sorted(set(required_ws) - seen_ws)
if missing_ws:
    sys.exit(f"ERROR: workspace crate(s) {missing_ws} missing from resolved cargo metadata")

def package_identities(lock_path: pathlib.Path) -> dict[str, set[tuple[str, str | None, str | None]]]:
    out: dict[str, set[tuple[str, str | None, str | None]]] = {}
    for p in tomllib.loads(lock_path.read_text(encoding="utf-8")).get("package", []):
        ident = (p["version"], p.get("source"), p.get("checksum"))
        out.setdefault(p["name"], set()).add(ident)
    return out

pencil_lock = expected / "Cargo.lock"
want = package_identities(pencil_lock)
got = package_identities(pathlib.Path(sys.argv[3]))
if api == "tenferro-e2" and ("pencil-fftw" in got or "pencil-fftw" in seen_ws):
    sys.exit("ERROR: E2 resolved the retired pencil-fftw crate")
for crate in (*required_ws, "rsmpi-rt", "num-complex"):
    if crate not in want or crate not in got:
        sys.exit(f"ERROR: required crate {crate} missing in lockfile comparison ({pencil_lock})")
    if want[crate] != got[crate]:
        sys.exit(f"ERROR: {crate} resolved to {sorted(got[crate])}, expected {sorted(want[crate])} from {pencil_lock}")
for crate in ("rustfft", "realfft", "tenferro-fft", "tenferro-cpu", "tenferro-tensor"):
    if crate in got:
        if crate not in want:
            sys.exit(f"ERROR: provider {crate} resolved in pbench ({sorted(got[crate])}) but absent from {pencil_lock}")
        if want[crate] != got[crate]:
            sys.exit(f"ERROR: provider {crate} resolved to {sorted(got[crate])}, expected {sorted(want[crate])} from {pencil_lock}")

tracked_deps = (
    "rsmpi-rt",
    "num-complex",
    "rustfft",
    "realfft",
    "tenferro-fft",
    "tenferro-cpu",
    "tenferro-tensor",
)
for pkg in meta["packages"]:
    pname = pkg["name"]
    if pname in tracked_deps and pname in want:
        want_ver_src = {(v, s) for (v, s, _) in want[pname]}
        got_ver_src = (pkg["version"], pkg.get("source"))
        if got_ver_src not in want_ver_src:
            sys.exit(
                f"ERROR: cargo metadata package {pname} resolved to {got_ver_src!r} "
                f"(manifest_path={pkg.get('manifest_path')}), expected {sorted(want_ver_src)} from {pencil_lock}"
            )
        if pkg.get("source") is None:
            mpath = pathlib.Path(pkg["manifest_path"]).resolve()
            if not str(mpath).startswith(str(expected) + "/"):
                sys.exit(
                    f"ERROR: local path override detected for {pname} at {mpath} outside {expected}"
                )
PY

artifact="$target/$subdir/pbench"
[[ -x "$artifact" ]] || { echo "ERROR: $artifact was not built" >&2; exit 1; }
artifact_info="$(env -i "${CLEAN_ENV_ARGS[@]}" "$artifact" info)"
python3 - "$artifact_info" "$rev" "$dirty" "$profile" "$rustc_ver" "$CODEGEN_SHA" "$measured_api" <<'PY'
import sys

info_lines, want_rev, want_dirty, want_profile, want_rustc, want_codegen, want_api = sys.argv[1:8]
kv: dict[str, str] = {}
for line in info_lines.splitlines():
    if "=" in line:
        k, v = line.split("=", 1)
        kv[k.strip()] = v.strip()
for key, want in (
    ("pencil.commit", want_rev),
    ("pencil.dirty", want_dirty),
    ("build.profile", want_profile),
    ("build.rustc", want_rustc),
    ("build.codegen_sha256", want_codegen),
    ("build.measured_api", want_api),
):
    if kv.get(key) != want:
        sys.exit(
            f"ERROR: built pbench embedded {key}={kv.get(key)!r} != expected {want!r}"
        )
PY
elf_sha="$(sha256sum "$artifact" | cut -d' ' -f1)"
lock_sha="$(sha256sum "$ws_dir/Cargo.lock" | cut -d' ' -f1)"

mkdir -p "$target/builds"
if [[ -n "$paired_t0_run" ]]; then
    pair_tag="$(printf '%s\0%s\0%s' "$paired_t0_run" "$paired_t0_sha" "$paired_t0_reg" | sha256sum | cut -c1-12)"
    slot_dir="$(mktemp -d "$target/builds/paired-${paired_t0_run}-${pair_tag}.XXXXXX")"
else
    slot_dir="$(mktemp -d "$target/builds/unpaired.XXXXXX")"
fi
stage_dir="$slot_dir/.stage"
bin_dir="$slot_dir/bin"
mkdir -p "$stage_dir"
tmp_tlock="$(mktemp "$target/.Cargo.lock.resolved.tmp.XXXXXX")"
install -m 755 "$artifact" "$stage_dir/pbench"
cp "$ws_dir/Cargo.lock" "$tmp_tlock"
cp "$ws_dir/Cargo.lock" "$stage_dir/Cargo.lock.resolved"
chmod 644 "$tmp_tlock" "$stage_dir/Cargo.lock.resolved"
mv -f "$tmp_tlock" "$target/Cargo.lock.resolved"

# Embed the split reporter's Python source in the archived launcher.
split_launcher_py="$PROJECT_DIR/pbench/launcher/split_launch.py"
[[ -f "$split_launcher_py" ]] || {
    echo "ERROR: $split_launcher_py is missing" >&2; exit 1; }

{
cat <<EOF
#!/usr/bin/env bash
# Generated launcher for pencil-rs $rev (pbench_elf_sha256: $elf_sha, resolved_lock_sha256: $lock_sha).
# Dispatches local regimes directly in-process and distributed regimes via mpiexec
# inside pinned.sh's inherited taskset CPU affinity (--bind-to none).
set -euo pipefail
HERE="\$(cd "\$(dirname "\$0")" && pwd)"
EXPECTED_ELF_SHA="$elf_sha"
EXPECTED_LOCK_SHA="$lock_sha"
EXPECTED_MEASURED_API="$measured_api"
EXPECTED_T0_RUN="$paired_t0_run"
EXPECTED_T0_EVIDENCE_SHA="$paired_t0_sha"
EXPECTED_T0_REG_COMMIT="$paired_t0_reg"
actual_elf_sha="\$(sha256sum "\$HERE/pbench" | cut -d' ' -f1)"
if [[ "\$actual_elf_sha" != "\$EXPECTED_ELF_SHA" ]]; then
    echo "ERROR: pbench ELF SHA-256 mismatch (got \$actual_elf_sha, expected \$EXPECTED_ELF_SHA)" >&2
    exit 1
fi
subcmd="\${1:-}"
if [[ "\$subcmd" == "info" ]]; then
    "\$HERE/pbench" "\$@"
    if [[ -n "\$EXPECTED_T0_RUN" ]]; then
        printf 't0.baseline_run=%s\nt0.baseline_evidence_sha256=%s\n' "\$EXPECTED_T0_RUN" "\$EXPECTED_T0_EVIDENCE_SHA"
        if [[ -n "\$EXPECTED_T0_REG_COMMIT" ]]; then
            printf 't0.registration_commit=%s\n' "\$EXPECTED_T0_REG_COMMIT"
        fi
    fi
    exit 0
fi
EOF
cat <<'PBENCH_SPLIT_LAUNCH_HEAD'
regime=""
ranks="1"
rows=""
families=""
args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
    case "${args[i]}" in
        --regime) regime="${args[i+1]:-}" ;;
        --threads) ranks="${args[i+1]:-1}" ;;
        --rows) rows="${args[i+1]:-}" ;;
        --family) families="${args[i+1]:-}" ;;
    esac
done
if [[ "$regime" != dist* ]]; then
    exec "$HERE/pbench" "$@"
fi
# Only older checkouts have legacy mixed plans to isolate from unified FFTW.
split=0
if [[ "$EXPECTED_MEASURED_API" != "tenferro-e2" && ",${rows// /}," == *,fftw,* ]]; then
    legacy=0
    unified=0
    IFS=',' read -r -a family_list <<< "$families"
    for family in "${family_list[@]}"; do
        family="${family// /}"
        if [[ -z "$family" ]]; then
            continue
        fi
        if [[ "$family" == dist_mixed_* ]]; then
            legacy=1
        else
            unified=1
        fi
    done
    if (( legacy && unified )); then
        split=1
    fi
fi
if (( ! split )); then
    exec mpiexec --oversubscribe --bind-to none -n "$ranks" "$HERE/pbench" "$@"
fi
python3 - --pbench "$HERE/pbench" --ranks "$ranks" -- "$@" <<'PBENCH_SPLIT_LAUNCH_PY'
PBENCH_SPLIT_LAUNCH_HEAD
cat "$split_launcher_py"
cat <<'PBENCH_SPLIT_LAUNCH_TAIL'
PBENCH_SPLIT_LAUNCH_PY
PBENCH_SPLIT_LAUNCH_TAIL
} > "$stage_dir/pbench-launch"
chmod 755 "$stage_dir/pbench-launch"
mv -T "$stage_dir" "$bin_dir"

{
    printf 'PENCIL_REV=%q\n' "$rev"
    printf 'PENCIL_DIRTY=%q\n' "$dirty"
    printf 'PENCIL_DIR=%q\n' "$PENCIL_DIR"
    printf 'BIN_DIR=%q\n' "$bin_dir"
    printf 'BUILD_FEATURES=%s\n' "$FEATURES"
    if [[ -n "${PBENCH_BUILD_NONCE:-}" ]]; then
        printf 'PBENCH_BUILD_NONCE=%q\n' "$PBENCH_BUILD_NONCE"
    fi
} > "$OUT_FILE"
echo "built pbench ($elf_sha) for pencil-rs $rev (dirty=$dirty, api=$measured_api) in $bin_dir" >&2
