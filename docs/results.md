# Results and evidence layout

This repository separates raw machine-validated evidence from rendered human-readable Markdown reports, following `campaign-toolkit` conventions.

## Raw evidence under `data/results/`

Each completed `scripts/record_run.py <profile> <suite>` invocation writes one directory at `data/results/<profile>/<suite>/<timestamp>[-<label>]/` containing:

- `run.yaml`, the complete timing-v2 manifest recording commit identities (`library`, `harness`, `toolkit`), binary SHA-256, host CPU, power, and NUMA topology, toolchain versions, thread and CPU-set allocation checks, and file lists.
- `verify-<regime>-<threads>t.csv` and `.csv.affinity`, the untimed numerical and steady-state allocation verification census run before timing.
- `run<set>-<regime>-<threads>t.csv` and `.csv.affinity`, the chronological timing-v2 sample arrays (`samples_ms`) across rotated backend process sets.
- `<stem>.guard`, the `pinned.sh` pre-run and post-run `3 s` idle gate log paired 1-to-1 with every `verify-*.csv`, `run*-*.csv`, and `gates-<regime>-<threads>t` pass (`idle before and after` witness).
- `binary-info.txt`, the `pbench-launch info` snapshot recorded by `campaign_toolkit.record_run` before timing starts (`pencil.commit`, `pencil.dirty`, `build.profile`, `build.rustc`, `build.codegen_sha256`, `mpi.library_version`, `mpi.library_sha256`, `fftw.available`, `fftw.f64_version`, `fftw.f64_sha256`, `fftw.f32_version`, `fftw.f32_sha256`), cross-checked by `scripts/record_gates.py` and `scripts/check_t0_gates.py`.
- `pbench-launch`, `Cargo.lock.resolved`, `suite.yaml`, and `cpu-policies.json`, archived copies of the generated launcher wrapper (`EXPECTED_ELF_SHA`, `EXPECTED_LOCK_SHA`, and on non-`T0` candidates `EXPECTED_T0_RUN` / `EXPECTED_T0_EVIDENCE_SHA` / `EXPECTED_T0_REG_COMMIT`), resolved lockfile, the recorded suite declaration YAML (`suite_sha256` required to appear in trusted `benchmarks/t0-gates.yaml`'s `approved_suite_sha256` loaded from `origin/${GITHUB_BASE_REF}` on pull requests, and verified against `harness.commit` in git), and the mandatory timed per-CPU `cpufreq` policy snapshot (`governor` and positive `scaling_max_freq_khz` across every CPU in `threads.cpu_sets`).
- `gates.json`, immutable companion output from `scripts/record_gates.py` (executed under `pinned.sh` on `run.yaml`'s `threads.cpu_sets`, using a fixed-inode `fcntl.flock` lock under `target/locks/` plus `.record_gates.txn` crash recovery so interrupted runs roll back partial files cleanly while refusing to overwrite any committed `gates.json`, archived launcher/lockfile/suite, or `gates-*.guard` log, verifying clean working-tree `MEASUREMENT_HARNESS_PATHS` matching `run.yaml`'s `harness.commit` before and after gate collection, and refusing to run without `cpu-policies.json`) bound to `suite_id`, `suite_sha256`, `library_commit`, `binary_sha256`, `pbench_elf_sha256`, `resolved_lock_sha256`, `build_profile`, `build_rustc`, `build_codegen_sha256`, `mpi_library_version`, `mpi_library_sha256`, `fftw_available`, `fftw_f64_version`, `fftw_f64_sha256`, `fftw_f32_version`, `fftw_f32_sha256`, live `host` (`hostname`, `cpu`, `arch`, `logical_cpus`, `numa`, and turbo-off `power` verified before and after gate collection), `measured_cpu_policies` (matching `cpu-policies.json`), `pinned`, `cpu_sets`, `observed_cpu_sets`, and `guard_logs`, recording `plan_ms`, `first_exec_ms`, separate forward-first and inverse-first per-rank allocation call and requested-byte series (`fwd_first_by_rank`, `fwd_steady_by_rank`, `post_fwd_inv_first_by_rank`, `post_fwd_inv_steady_by_rank`, `inv_first_independent`, `inv_first_by_rank`, `post_inv_fwd_first_by_rank`, `inv_steady_by_rank`, `post_inv_fwd_steady_by_rank`, and `*_bytes_by_rank`), `transport_fwd_by_rank`, `transport_inv_by_rank`, and strictly positive `max_rank_peak_live_bytes` per cell for `scripts/check_t0_gates.py`. Harness comparability requires clean `40`-hex `harness.commit` and compares measurement-affecting paths (`MEASUREMENT_HARNESS_PATHS`), so `T0` registration commits that only add `data/results/`, `result/`, or `active_t0_baselines` remain comparable without weakening harness provenance.
- `t0_baseline.txt` (mandatory on every non-`T0` candidate run) and suite-level `data/results/<profile>/<suite>/premeasurement-pairings.jsonl` (outside the candidate run directory), persisting `<t0_dir_name> <64-hex-t0-evidence-sha256> <40-hex-t0-registration-commit>` to disk (`T0.timestamp <= reg_commit.committer_date <= started.recorded_at <= candidate.timestamp`, with `reg_commit` required to be the exact activation commit on `main`'s `--first-parent` trunk and an ancestor of `run.yaml`'s `harness.commit`) and stamping `pbench-launch` (`binary.sha256`), `binary-info.txt`, and `gates.json` before candidate measurement starts. New or modified candidate runs must match the single pre-committed `active_t0_baselines.<profile>.<suite>` entry registered on `main` via `scripts/pin_active_t0.py`, while unchanged historical candidates continue to validate against their recorded `t0_registration_commit` after later 72-hour `T0` baseline refreshes.

## Rendered reports under `result/`

- `result/INDEX.md` lists the current published report per `(suite, profile)` pair and flags stale runs when commits touch `invalidated_by` paths.
- `result/HISTORY.md` lists every published snapshot in reverse chronological order.
- `result/<profile>/<suite>/<page>.md` renders the tables and provenance metadata for one validated `run.yaml` via `scripts/publish_report.py` (which enforces `scripts/check_t0_gates.py` before writing any report page).

Regenerate the index files after publishing a validated run:

```sh
python scripts/validate_run.py data/results/*/*/*/run.yaml
python scripts/gen_index.py --write
```
