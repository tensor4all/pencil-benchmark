#!/usr/bin/env bash
# Build `pbench` linked by path against the named `pencil-rs` checkout, into a target
# directory keyed by that checkout's commit, and install `pbench` + `pbench-launch` into BIN_DIR.
#
#   build_for_pencil_rev.sh <pencil-rs-dir> <out-var-file> [bin...]
#
# Writes shell assignments to <out-var-file>:
#   PENCIL_REV, PENCIL_DIRTY, PENCIL_DIR, BUILD_FEATURES, BIN_DIR
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PENCIL_DIR="$(cd "${1:?pencil-rs checkout required}" && pwd -P)"
OUT_FILE="${2:?output variable file required}"
shift 2
BINS=("$@")
[[ ${#BINS[@]} -gt 0 ]] || BINS=(pbench-launch)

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

profile_flag=(); subdir=debug
if [[ "$profile" == release ]]; then
    profile_flag=(--release); subdir=release
elif [[ "$profile" == ci ]]; then
    profile_flag=(--profile ci); subdir=ci
fi

FEATURES="${BENCH_FEATURES:-}"
feature_flag=(); [[ -n "$FEATURES" ]] && feature_flag=(--features "$FEATURES")

# Seed resolution from $PENCIL_DIR/Cargo.lock so resolved provider versions match the
# measured pencil-rs commit's lockfile reported by campaign-toolkit, then restore
# pencil-benchmark's committed Cargo.lock on exit.
lock_backup="$(mktemp)"
meta_file="$(mktemp)"
patch_file="$(mktemp --suffix=.toml)"
cp "$PROJECT_DIR/Cargo.lock" "$lock_backup"
restore_lock() { cp "$lock_backup" "$PROJECT_DIR/Cargo.lock"; rm -f "$lock_backup" "$meta_file" "$patch_file"; }
trap restore_lock EXIT
cp "$PENCIL_DIR/Cargo.lock" "$PROJECT_DIR/Cargo.lock"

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
RUSTC_WRAPPER= CARGO_TARGET_DIR="$target" \
    PBENCH_PENCIL_REV="$rev" PBENCH_PENCIL_DIRTY="$dirty" \
    PBENCH_BUILD_PROFILE="$profile" PBENCH_RUSTC_VERSION="$rustc_ver" \
    env -u RAYON_NUM_THREADS -u OMP_NUM_THREADS \
    cargo build --manifest-path "$PROJECT_DIR/Cargo.toml" \
    ${profile_flag[@]+"${profile_flag[@]}"} -p pbench \
    ${feature_flag[@]+"${feature_flag[@]}"} "${PATCH_ARGS[@]}" --bin pbench >&2

# Verify that pencil-array and pencil-fft resolved to the named checkout path and that
# provider crate versions match $PENCIL_DIR/Cargo.lock.
CARGO_TARGET_DIR="$target" cargo metadata --manifest-path "$PROJECT_DIR/Cargo.toml" \
    --format-version 1 "${PATCH_ARGS[@]}" > "$meta_file"
python3 - "$PENCIL_DIR" "$meta_file" "$PROJECT_DIR/Cargo.lock" <<'PY'
import json, pathlib, sys, tomllib
expected = pathlib.Path(sys.argv[1]).resolve()
meta = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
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
for crate in (*required_ws, "rsmpi-rt", "num-complex"):
    if crate not in want or crate not in got:
        sys.exit(f"ERROR: required crate {crate} missing in lockfile comparison ({pencil_lock})")
    if want[crate] != got[crate]:
        sys.exit(f"ERROR: {crate} resolved to {sorted(got[crate])}, expected {sorted(want[crate])} from {pencil_lock}")
for crate in ("rustfft", "realfft", "tenferro-fft"):
    if crate in got:
        if crate not in want:
            sys.exit(f"ERROR: provider {crate} resolved in pbench ({sorted(got[crate])}) but absent from {pencil_lock}")
        if want[crate] != got[crate]:
            sys.exit(f"ERROR: provider {crate} resolved to {sorted(got[crate])}, expected {sorted(want[crate])} from {pencil_lock}")
PY

artifact="$target/$subdir/pbench"
[[ -x "$artifact" ]] || { echo "ERROR: $artifact was not built" >&2; exit 1; }
elf_sha="$(sha256sum "$artifact" | cut -d' ' -f1)"
lock_sha="$(sha256sum "$PROJECT_DIR/Cargo.lock" | cut -d' ' -f1)"

bin_dir="$target/bin"
mkdir -p "$bin_dir"
install -m 755 "$artifact" "$bin_dir/pbench"
cp "$PROJECT_DIR/Cargo.lock" "$target/Cargo.lock.resolved"
cp "$PROJECT_DIR/Cargo.lock" "$bin_dir/Cargo.lock.resolved"

cat > "$bin_dir/pbench-launch" <<EOF
#!/usr/bin/env bash
# Generated launcher for pencil-rs $rev (pbench_elf_sha256: $elf_sha, resolved_lock_sha256: $lock_sha).
# Dispatches local regimes directly in-process and distributed regimes via mpiexec
# inside pinned.sh's inherited taskset CPU affinity (--bind-to none).
set -euo pipefail
HERE="\$(cd "\$(dirname "\$0")" && pwd)"
EXPECTED_ELF_SHA="$elf_sha"
EXPECTED_LOCK_SHA="$lock_sha"
actual_elf_sha="\$(sha256sum "\$HERE/pbench" | cut -d' ' -f1)"
if [[ "\$actual_elf_sha" != "\$EXPECTED_ELF_SHA" ]]; then
    echo "ERROR: pbench ELF SHA-256 mismatch (got \$actual_elf_sha, expected \$EXPECTED_ELF_SHA)" >&2
    exit 1
fi
subcmd="\${1:-}"
if [[ "\$subcmd" == "info" ]]; then
    exec "\$HERE/pbench" "\$@"
fi
regime=""
ranks="1"
args=("\$@")
for ((i=0; i<\${#args[@]}; i++)); do
    case "\${args[i]}" in
        --regime) regime="\${args[i+1]:-}" ;;
        --threads) ranks="\${args[i+1]:-1}" ;;
    esac
done
if [[ "\$regime" == dist* ]]; then
    exec mpiexec --oversubscribe --bind-to none -n "\$ranks" "\$HERE/pbench" "\$@"
else
    exec "\$HERE/pbench" "\$@"
fi
EOF
chmod 755 "$bin_dir/pbench-launch"

{
    printf 'PENCIL_REV=%q\n' "$rev"
    printf 'PENCIL_DIRTY=%q\n' "$dirty"
    printf 'PENCIL_DIR=%q\n' "$PENCIL_DIR"
    printf 'BIN_DIR=%q\n' "$bin_dir"
    printf 'BUILD_FEATURES=%s\n' "$FEATURES"
} > "$OUT_FILE"
echo "built pbench ($elf_sha) for pencil-rs $rev (dirty=$dirty) in $bin_dir" >&2
