# Results and evidence layout

This repository separates raw machine-validated evidence from rendered human-readable Markdown reports, following `campaign-toolkit` conventions.

## Raw evidence under `data/results/`

Each completed `scripts/record_run.py <profile> <suite>` invocation writes one directory at `data/results/<profile>/<suite>/<timestamp>[-<label>]/` containing:

- `run.yaml`, the complete timing-v2 manifest recording commit identities (`library`, `harness`, `toolkit`), binary SHA-256, host CPU, power, and NUMA topology, toolchain versions, thread and CPU-set allocation checks, and file lists.
- `verify-<regime>-<threads>t.csv` and `.csv.affinity`, the untimed numerical and steady-state allocation verification census run before timing.
- `run<set>-<regime>-<threads>t.csv` and `.csv.affinity`, the chronological timing-v2 sample arrays (`samples_ms`) across rotated backend process sets.
- `<stem>.guard`, the `pinned.sh` pre-run and post-run `3 s` idle gate log paired 1-to-1 with every `verify-*.csv` and `run*-*.csv` (`idle before and after` witness).
- `binary-info.txt`, the `pbench-launch info` snapshot recorded by `campaign_toolkit.record_run` before timing starts (`pencil.commit`, `pencil.dirty`, `build.profile`, `build.rustc`, `mpi.library_version`, `mpi.library_sha256`, `fftw.available`, `fftw.f64_version`, `fftw.f64_sha256`, `fftw.f32_version`, `fftw.f32_sha256`), cross-checked by `scripts/record_gates.py` and `scripts/check_t0_gates.py`.
- `pbench-launch` and `Cargo.lock.resolved`, archived copies of the generated launcher wrapper and resolved lockfile whose `EXPECTED_ELF_SHA` and `EXPECTED_LOCK_SHA` verify the exact `pbench` ELF and dependency `(version, source, checksum)` tuples built from `$PENCIL_DIR/Cargo.lock`.
- `gates.json`, companion output from `scripts/record_gates.py` bound to `library_commit`, `binary_sha256`, `pbench_elf_sha256`, `resolved_lock_sha256`, `build_profile`, `build_rustc`, `mpi_library_version`, `mpi_library_sha256`, `fftw_available`, `fftw_f64_version`, `fftw_f64_sha256`, `fftw_f32_version`, and `fftw_f32_sha256`, recording `plan_ms`, `first_exec_ms`, `fwd_first_by_rank`, `fwd_steady_by_rank`, `post_fwd_inv_first_by_rank`, `inv_first_independent`, `inv_first_by_rank`, `inv_steady_by_rank`, `transport_fwd_by_rank`, `transport_inv_by_rank`, and `max_rank_peak_live_bytes` per cell for `scripts/check_t0_gates.py`.

## Rendered reports under `result/`

- `result/INDEX.md` lists the current published report per `(suite, profile)` pair and flags stale runs when commits touch `invalidated_by` paths.
- `result/HISTORY.md` lists every published snapshot in reverse chronological order.
- `result/<profile>/<suite>/<page>.md` renders the tables and provenance metadata for one validated `run.yaml` via `scripts/publish_report.py` (which enforces `scripts/check_t0_gates.py` before writing any report page).

Regenerate the index files after publishing a validated run:

```sh
python scripts/validate_run.py data/results/*/*/*/run.yaml
python scripts/gen_index.py --write
```
