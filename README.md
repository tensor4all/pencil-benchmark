# pencil-benchmark

Benchmark campaign for [`tensor4all/pencil-rs`](https://github.com/tensor4all/pencil-rs) built on [`tensor4all/campaign-toolkit`](https://github.com/tensor4all/campaign-toolkit). This repository records reproducible timing-v2 evidence, per-rank steady-state and non-transport Rust heap allocation counts, and across-rank peak Rust-owned live bytes for local and MPI-distributed pencil FFTs and transposes.

Published reports live in [`result/INDEX.md`](result/INDEX.md) and [`result/HISTORY.md`](result/HISTORY.md). Predeclared `T0` acceptance and noise disqualification rules live in [`benchmarks/t0-gates.yaml`](benchmarks/t0-gates.yaml) and [`docs/timing-policy.md`](docs/timing-policy.md).

## Suites

- `pencil-local` (`benchmarks/suites/pencil-local.yaml`) measures single-process `f32` and `f64` transforms across `rustfft` and runtime-loaded `fftw` for 1D C2C, R2C, C2R, DCT/DST I through IV, and DHT at lengths `1`, `63`, `64`, and `256` with batch `64`, plus 3D column-major in-place C2C and `LocalTransposePlan` on `32x32x32` and `64x64x64`.
- `pencil-distributed` (`benchmarks/suites/pencil-distributed.yaml`) measures `1`, `4`, and `6` MPI ranks at one thread per rank across `f32` and `f64`, `rustfft` and `fftw`, out-of-place and same-type in-place execution, and both `Alltoallv` and `PointToPoint` transports. Regimes cover `32x32x32` and `64x64x64` C2C, R2C, standalone C2R, DCT-II, DHT, mixed C2C+R2R, and mixed R2C+R2R, plus real reduction length `1` (`1x24x24`) and logical rank `9` (`12x12x12` with `6` extra axes).

## Prerequisites

- Rust `1.96.0` or newer with `rustfmt` and `clippy`
- A C MPI installation providing `mpicc` and `mpiexec`, plus `libclang` for `rsmpi-sys`
- Runtime `libfftw3` (`f64`) and `libfftw3f` (`f32`) shared libraries when testing the `fftw` row
- Python `3.11` or newer with `requirements.txt` installed

## Setup and verification

Install the Python dependencies, fetch the pinned `pencil-rs` commit from `pins/pencil-rs.rev`, and run the declaration and Rust checks:

```sh
python -m pip install -r requirements.txt
python -m campaign_toolkit.declarations
python -m unittest discover -s tests -v
./scripts/setup_extern_deps.sh
cargo fmt --all -- --check
cargo clippy --workspace --profile ci --all-targets --locked -- -D warnings
cargo test --workspace --profile ci --locked
./scripts/build_for_pencil_rev.sh extern/pencil-rs /tmp/pbench-build.env pbench-launch
```

## Recording a pinned run on a quiet host

Run timed recordings only on a quiet machine declared in `benchmarks/profiles.yaml`, with CPU turbo boost disabled and the observer process pinned off the measured L3 socket. `benchmarks/scripts/pinned.sh` checks `/proc/stat` across a `3 s` idle window before and after each launch and exits with code `75` if any measured CPU exceeds 5% busy utilization.

`scripts/record_run.py` wraps `campaign_toolkit.record_run --no-publish`, records `<run-dir>/gates.json` (plus archived `pbench-launch` and `Cargo.lock.resolved`) via `scripts/record_gates.py`, and publishes via `scripts/publish_report.py` only after `scripts/check_t0_gates.py` passes:

```sh
taskset -c 0-15 python scripts/record_run.py xeon6226r-cpu pencil-local
taskset -c 0-15 python scripts/record_run.py xeon6226r-cpu pencil-distributed
```

To inspect raw timing and gate outputs before publishing reports, pass `--no-publish` and run each stage explicitly:

```sh
taskset -c 0-15 python scripts/record_run.py xeon6226r-cpu pencil-local --no-publish
taskset -c 0-15 python scripts/record_run.py xeon6226r-cpu pencil-distributed --no-publish
source /tmp/pbench-build.env
python scripts/record_gates.py pencil-local --binary "$BIN_DIR/pbench-launch" --run-dir <local-run-dir>
python scripts/record_gates.py pencil-distributed --binary "$BIN_DIR/pbench-launch" --run-dir <dist-run-dir>
python scripts/check_t0_gates.py --baseline-run <local-run-dir>
python scripts/check_t0_gates.py --baseline-run <dist-run-dir>
python scripts/publish_report.py <local-run-dir>
python scripts/publish_report.py <dist-run-dir>
python scripts/gen_index.py --write
```

## Evaluating a candidate against T0

Compare a candidate run directory against the `T0` (`26c11b0275b19c76314bd4e845537907de28d997`) baseline run directory:

```sh
python scripts/check_t0_gates.py \
	--gates benchmarks/t0-gates.yaml \
	--baseline-run <t0-run-dir> \
	--candidate-run <candidate-run-dir>
```

`scripts/check_t0_gates.py` exits with `0` when all gates hold, `1` when validation or a regression gate fails, and `2` (`VERDICT: INCONCLUSIVE`) when any cell in either run exceeds the 5% relative half-IQR noise ceiling.

## License

Licensed under the MIT License, matching `tensor4all/pencil-rs` and `tensor4all/campaign-toolkit`. See [`LICENSE`](LICENSE).
