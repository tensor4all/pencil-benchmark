# pencil-benchmark

Benchmark campaign for [`tensor4all/pencil-rs`](https://github.com/tensor4all/pencil-rs) built on [`tensor4all/campaign-toolkit`](https://github.com/tensor4all/campaign-toolkit). This repository records reproducible timing-v2 evidence, per-rank steady-state and non-transport Rust heap allocation counts, and across-rank peak Rust-owned live bytes for local and MPI-distributed pencil FFTs and transposes.

Published reports live in [`result/INDEX.md`](result/INDEX.md) and [`result/HISTORY.md`](result/HISTORY.md). Predeclared `T0` acceptance and noise disqualification rules live in [`benchmarks/t0-gates.yaml`](benchmarks/t0-gates.yaml) and [`docs/timing-policy.md`](docs/timing-policy.md).

## Suites

- `pencil-local` (`benchmarks/suites/pencil-local.yaml`) measures single-process `f32` and `f64` transforms across `rustfft` and runtime-loaded `fftw` for 1D C2C, R2C, C2R, DCT/DST I through IV, and DHT at lengths `63`, `64`, and `256`, and for 1D C2C, R2C, C2R, DCT-II, DST-II, and DHT at length `1`, all with batch `64` (batch `4096` for the length-`1` DHT, whose batch-`64` samples are too short to time), plus 3D column-major in-place C2C and `LocalTransposePlan` on `32x32x32` and `64x64x64`.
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
./scripts/setup_extern_deps.sh
python -m campaign_toolkit.declarations
python -m unittest discover -s tests -v
cargo fmt --all -- --check
cargo clippy --workspace --profile ci --all-targets --locked -- -D warnings
cargo test --workspace --profile ci --locked
./scripts/build_for_pencil_rev.sh extern/pencil-rs /tmp/pbench-build.env pbench-launch
```

## Verify an E2 checkout without timing

Use a clean `pencil-rs` clone that has retired `pencil-fftw`. Set `PENCIL_E2` to its path. You do not need to change `pins/pencil-rs.rev` or register a baseline for this check.

```sh
RUSTUP_TOOLCHAIN=1.96.0 ./scripts/build_for_pencil_rev.sh "$PENCIL_E2" target/e2.env pbench-launch
. target/e2.env
python scripts/verify_e2.py "$BIN_DIR/pbench-launch"
```

`info` reports `build.measured_api=tenferro-e2`. The driver uses `tenferro-fft` directly for local FFTs and `MpiFftPlan` for distributed FFTs. It runs both providers for DCT, DST, and DHT where declared. The six retired mixed families remain in the distributed grid with explicit skip notes. The only other skips are the two CPU-only local 3D families on the `fftw` row.

The check requires both FFTW precisions. It validates the numerical results and skips, not the runtime or peak-memory limits. An official comparison still needs a fresh registered T0 built from matching measurement sources. See the [E2 work log](docs/worklogs/e2-driver.md).

## Recording a pinned run on a quiet host

Run timed recordings only on a quiet machine declared in `benchmarks/profiles.yaml`, with CPU turbo boost disabled and the observer process pinned off the measured L3 socket. `benchmarks/scripts/pinned.sh` checks `/proc/stat` across a `3 s` idle window before and after each launch and exits with code `75` if any measured CPU exceeds 5% busy utilization.

`scripts/record_run.py` wraps `campaign_toolkit.record_run --no-publish`, records `<run-dir>/gates.json` (plus archived `pbench-launch` and `Cargo.lock.resolved`) via `scripts/record_gates.py`, and publishes via `scripts/publish_report.py` only after `scripts/check_t0_gates.py` passes:

```sh
taskset -c 0-15 python scripts/record_run.py xeon6226r-cpu pencil-local --aa 8
taskset -c 0-15 python scripts/record_run.py xeon6226r-cpu pencil-distributed --aa 8
```

To inspect raw timing and gate outputs before publishing reports, pass `--no-publish` and run `record_run.py --no-publish` -> `record_gates.py --run-dir` -> `check_t0_gates.py` per suite (`record_gates.py --run-dir` automatically snapshots and archives the isolated per-pairing `pbench-launch` recorded in `<run-dir>/run.yaml` `binary.path`). Run `publish_report.py` and `gen_index.py` only when publishing the revision named in `pins/pencil-rs.rev`; for a 72-hour `T0` baseline refresh after `pins/pencil-rs.rev` has moved to an adopted candidate, pass `--checkout <t0-pencil-rs-checkout>` to `scripts/record_run.py` — or in the manual `--no-publish` flow, stop after `check_t0_gates.py --baseline-run` and register `T0` with `scripts/pin_active_t0.py` without overwriting `result/`:

```sh
# Suite 1 (pencil-local): record timing -> collect & archive gates -> evaluate T0 gates
taskset -c 0-15 python scripts/record_run.py xeon6226r-cpu pencil-local --aa 8 --no-publish
python scripts/record_gates.py pencil-local --run-dir <local-run-dir>
# Use --baseline-run <local-run-dir> when recording T0, or --candidate-run <local-run-dir> for non-T0 candidates:
python scripts/check_t0_gates.py --baseline-run <local-run-dir>

# Suite 2 (pencil-distributed): record timing -> collect & archive gates -> evaluate T0 gates
taskset -c 0-15 python scripts/record_run.py xeon6226r-cpu pencil-distributed --aa 8 --no-publish
python scripts/record_gates.py pencil-distributed --run-dir <dist-run-dir>
# Use --baseline-run <dist-run-dir> when recording T0, or --candidate-run <dist-run-dir> for non-T0 candidates:
python scripts/check_t0_gates.py --baseline-run <dist-run-dir>

# Only when publishing the revision currently tracked in pins/pencil-rs.rev:
python scripts/publish_report.py <local-run-dir>
python scripts/publish_report.py <dist-run-dir>
python scripts/gen_index.py --write

# If a manual --no-publish candidate run is noisy (exit 2 INCONCLUSIVE) or fails gates,
# record its disqualification in premeasurement-pairings.jsonl and remove the run directory
# before repeating the full suite run:
python scripts/record_run.py --disqualify-run <candidate-run-dir> --reason inconclusive_noise
```

## Evaluating a candidate against T0

Register a recorded `T0` baseline directory in `benchmarks/t0-gates.yaml` (`active_t0_baselines`) on `main` before measuring any non-`T0` candidate:

```sh
python scripts/pin_active_t0.py <t0-run-dir>
```

Compare a candidate run directory against the `T0` (`26c11b0275b19c76314bd4e845537907de28d997`) baseline run directory:

```sh
python scripts/check_t0_gates.py \
	--gates benchmarks/t0-gates.yaml \
	--baseline-run <t0-run-dir> \
	--candidate-run <candidate-run-dir>
```

`scripts/check_t0_gates.py` exits with `0` (`VERDICT: PASS`) when all gates hold, `1` (`VERDICT: FAIL`) when validation or a regression gate fails, `2` (`VERDICT: INCONCLUSIVE`) when any cell in either run exceeds the 5% noise ceiling (the relative half-IQR of a sample set, or the cross-set spread of the set medians: their half-range over their median, or, for the suites in `noise_disqualification.set_median_suites`, their relative half-IQR or a majority of slow sets after excluding up to 2 outlier sets per cell; see [`docs/timing-policy.md`](docs/timing-policy.md)) or a gate guard log records a busy-after-run attempt, and `3` (`VERDICT: ERROR`) when a transient checker host/filesystem error (such as `ENOSPC` in temporary CSV staging, `EMFILE`, `ENOMEM`, or `EIO`) prevents gate evaluation. On exit `3`, `scripts/record_run.py` preserves the recorded run directory on disk without disqualifying it: do not run `--disqualify-run`; resolve the host condition and re-run `scripts/check_t0_gates.py` (then `scripts/publish_report.py` once gates pass). Exit `3` exists only for the checker, which reads committed evidence and can be re-run safely.

The peak live-byte gate compares the raw `max_rank_peak_live_bytes` unless the trusted policy sets `thresholds.exclude_empty_cpu_engine_live_bytes: true` and the cell recorded `cpu_engine_peak_windows` (`#235` E0). In that case only the empty `CpuEngine` construction a plan is handed is priced separately: the ratio uses the recorded after-constructor peak minus the bytes that constructor retains, per rank and window, while the raw field still reports the unadjusted peak. E0 records this split for local `c2c_nd_inplace` and unified distributed C2C, R2C, and C2R. E2 also records it for local 1D FFTs and distributed R2R and DHT. The split must reproduce the raw peak. Neither `T0` nor `local_transpose` can supply one. The separate FFT calibration applies only to the original E0 revision and measurement sources.

Gate collection is never retried on the same run: a failed `scripts/record_gates.py`, transient host errors such as `ENOSPC` included, is a gate failure, because re-running it could hide guard evidence such as a busy-after-run attempt. In the automatic flow `scripts/record_run.py` disqualifies the candidate run; if gate WAL recovery shows that `gates.json` was committed before the failure, it proceeds to `scripts/check_t0_gates.py` instead. If no `gates.json` was committed, an operator interrupt (exit `130`/`143`), a signal kill (for example the OOM killer), or a gate WAL that cannot be recovered keeps the candidate run on disk for inspection only. In the manual `--no-publish` flow nothing is quarantined automatically: after a failed `record_gates.py --run-dir`, run `scripts/check_t0_gates.py` on the run only if `gates.json` exists, and run `python scripts/record_run.py --disqualify-run <candidate-run-dir> --reason <reason>` if there is no `gates.json` or the checker reports an uncommitted gate WAL. Do not follow that diagnostic's hint to recover with `record_gates.py`, because recovery is followed by a fresh gate collection. A T0 baseline run is never quarantined automatically; record a fresh baseline instead of re-running gate collection on it.

## License

Licensed under the MIT License, matching `tensor4all/pencil-rs` and `tensor4all/campaign-toolkit`. See [`LICENSE`](LICENSE).
