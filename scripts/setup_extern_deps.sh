#!/usr/bin/env bash
# Materialise extern/pencil-rs at the revision pinned in pins/pencil-rs.rev.
#
#   setup_extern_deps.sh                  # clone tensor4all/pencil-rs at pins/pencil-rs.rev
#   setup_extern_deps.sh --measured DIR   # clone locally from DIR and checkout pins/pencil-rs.rev
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PIN_FILE="$PROJECT_DIR/pins/pencil-rs.rev"
LINK="$PROJECT_DIR/extern/pencil-rs"
URL="https://github.com/tensor4all/pencil-rs.git"

MEASURED_SRC=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --measured) MEASURED_SRC="${2:?--measured needs a directory}"; shift 2 ;;
        *) echo "ERROR: unknown argument $1" >&2; exit 2 ;;
    esac
done

rev="$(sed -n 's/^[[:space:]]*\([0-9a-f]\{7,40\}\)[[:space:]]*$/\1/p' "$PIN_FILE" | tail -1)"
[[ -n "$rev" ]] || { echo "ERROR: $PIN_FILE names no revision" >&2; exit 1; }

mkdir -p "$PROJECT_DIR/extern"
if [[ -n "$MEASURED_SRC" ]]; then
    src="$(cd "$MEASURED_SRC" && pwd -P)"
    [[ -f "$src/crates/pencil-fft/Cargo.toml" ]] || {
        echo "ERROR: $src is not a pencil-rs checkout" >&2; exit 1; }
    rm -rf "$LINK"
    git clone -q "$src" "$LINK"
    git -C "$LINK" remote set-url origin "$URL"
else
    if [[ -d "$LINK/.git" ]]; then
        git -C "$LINK" fetch -q --tags origin
    else
        rm -rf "$LINK"
        git clone -q "$URL" "$LINK"
    fi
fi

git -C "$LINK" checkout -q "$rev"
[[ -f "$LINK/crates/pencil-fft/Cargo.toml" ]] || {
    echo "ERROR: $LINK/crates/pencil-fft/Cargo.toml missing" >&2; exit 1; }
echo "pencil-rs at $(git -C "$LINK" rev-parse HEAD) ($(git -C "$LINK" log --oneline -1))"
