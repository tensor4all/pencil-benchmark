# `pencil-distributed` on `xeon6226r-cpu`

- pencil-rs commit: `26c11b0275b19c76314bd4e845537907de28d997`
- features: `default`
- pencil-rs backend rows: `num-complex` 0.4.6 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index); `realfft` 3.5.0 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index); `rustfft` 6.4.1 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index)
- pencil-benchmark commit: `06464978d4542dea8f41026bfe1cb7aa117b30af`
- toolkit commit: `6f2135c9f706b75732a67ed9801458604cf7f6b3`
- measured binary SHA-256: `8bcb6a0ab7cae25f20c62461d1b4598b6b60f1d6c9501f5dcdcdfd1bbd3e893f`
- hardware profile: `xeon6226r-cpu`
- host role: `development` — **provisional**: recorded on a development host, superseded by the measurement host's dataset
- timestamp: `2026-12-11T18:08:24.813421Z`
- timing policy: v2, median of 7 reps, priming 250 ms (time-based, identical on every row)
- guards: idle window 3 s, max busy 5.0% including SMT siblings, 3 attempts
- command: `scripts/record_run.py xeon6226r-cpu pencil-distributed --checkout /tmp/pencil-e0-reserved.VfQ58C/t0 --aa 8 --label e0-t0 --no-publish`
- raw data: `data/results/xeon6226r-cpu/pencil-distributed/20261211T173420Z-e0-t0/`

## What was measured

- **Workload** — Deterministic 3D real and complex distributed pencil fields across 1, 4, and 6 MPI ranks
(1 thread per rank). Before each timed iteration all ranks synchronize with `MPI_Barrier`,
execute a forward + inverse pair on pre-allocated workspace buffers, and aggregate the
iteration's wall time via `MPI_Allreduce(MPI_MAX)` so every sample in `samples_ms` is the
exact per-iteration maximum across MPI ranks.
  Source: Synthesized deterministically inside `pbench` (`pbench/src/distributed.rs`) against the
pinned `pencil-rs` revision in `pins/pencil-rs.rev`.
  Known blind spot: The `threads` axis in `campaign-toolkit` represents the MPI rank count (`1`, `4`, `6` processes at 1 thread per rank) launched via `mpiexec --oversubscribe --bind-to none -n <threads>` inside `pinned.sh`'s `taskset -c` cpuset.
  Known blind spot: During `E0` and `E1` coexistence (before `#2651` PR 2 `fftw` lands in `E2`), the new unified engine returns `Unsupported` for `fftw` + R2R/DHT; those rows must record `skipped` with an explicit note rather than falling back silently to CPU.
- **Rows** — one row per engine in every table below:
  - `rustfft` — Distributed pencil FFTs using `RustFFT`/`RealFFT` local stages over `pencil-array` checked transports.
    Identity: the measured `pencil-rs` revision in `library.commit`, pinned by `pins/pencil-rs.rev`
    As measured: `num-complex` 0.4.6 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index); `realfft` 3.5.0 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index); `rustfft` 6.4.1 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index)
  - `fftw` — Distributed pencil FFTs rebuilt via `.with_fftw(PlanOptions::default())` (`Estimate`, 1 thread per MPI rank).
    Identity: the measured `pencil-rs` revision in `library.commit` plus the host's runtime `libfftw3`/`libfftw3f` shared libraries
    Caveat: Emits `skipped` on hosts without both `f32` and `f64` FFTW runtimes, or for unified-engine `fftw` + R2R/DHT prior to `E2`.
    As measured: `num-complex` 0.4.6 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index); `realfft` 3.5.0 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index); `rustfft` 6.4.1 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index)

## Hardware

- CPU: `Intel(R) Xeon(R) Gold 6226R CPU @ 2.90GHz`
- logical CPUs: `32`
- L3: `44 MiB (2 instances)`
- L3 domains: `22 MiB shared per 16-core socket: 0-15, 16-31`
- OS / arch: `Linux 7.0.0-43-generic` / `x86_64`
- hostname: `shimanto`
- CPU sets: 1T -> `16`, 4T -> `16-19`, 6T -> `16-21`
- CPU allocation: read from Cpus_allowed_list of /proc/self/status, read inside the measured process (the harness's <csv>.affinity sidecar); **declared** = the wrapper pinned the process to the profile's list, **allocated** = the scheduler placed it and the list is its answer
  - 1T: **declared**, process allowed `16` (1 CPUs, per NUMA node 0/1, 27 cell(s) reported); matches the declaration
  - 4T: **declared**, process allowed `16-19` (4 CPUs, per NUMA node 0/4, 27 cell(s) reported); matches the declaration
  - 6T: **declared**, process allowed `16-21` (6 CPUs, per NUMA node 0/6, 27 cell(s) reported); matches the declaration
- CPU placement of this dataset: **(b) declared set** - the wrapper pinned each row to the profile's list; the site did not allocate it, and the set is a claim this harness enforced and read back.

Every timed cell matches a successful verification census, including operation variants.
Each cell is median of process medians ± sample SD of those medians; W is the median
within-process sample SD. All values are milliseconds. These are descriptive spreads,
not confidence intervals. The between-process spread includes the rotating-order schedule.
Each process retains 7 chronological calls; 8 complete process sets were declared and recorded.
Spread guide (computed from this run's own rows): per-engine between-start range median 2.05%, worst 22.99% among cells of 1 us or more (a sub-microsecond row is timer and scheduler jitter, not kernel time); 70 of 624 engine cells exceed 5% and carry `!`; median within-process relative SD 0.37%. A cell whose `±`, `W` or between-start range (the magnitude behind `!` and `p`) is as large as the difference you are reading is not evidence of a regression.
no row, so no ratio there is position-balanced). `!` marks a cell where some engine's own
per-start median range exceeds 5% of its median, and `p` a balanced cell whose estimated
position-effect ratio exceeds 1.05. Flagged cells are retained, not discarded; the
between-start variation can exceed the difference being compared.
`!` between-start range over 5%, `p` position effect over 5%, dispatch-dominated means the
row is under 20 us so 4T/8T pay thread-region start-up). Per-start ratios and every
chronological sample are in the run directory named at the top of this page (`run*.csv`).
These describe the recorded revisions; they are not a regression claim.

## dist-3d, f32, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_a2a/32x32x32/b1` | 0.538172 ± 0.00357745 (W 0.00294586) | 1.17497 ± 0.00449536 (W 0.00330467) |  |
| `dist_c2c_a2a/64x64x64/b1` | 6.59029 ± 0.0707719 (W 0.0105599) | 14.519 ± 0.0142184 (W 0.00579896) |  |
| `dist_c2c_inplace_a2a/32x32x32/b1` | 0.491324 ± 0.00331715 (W 0.00224914) | 1.14742 ± 0.00633513 (W 0.00262041) |  |
| `dist_c2c_inplace_a2a/64x64x64/b1` | 6.15372 ± 0.0674737 (W 0.00823534) | 14.8312 ± 0.0302662 (W 0.00499786) |  |
| `dist_c2c_inplace_p2p/32x32x32/b1` | 0.499302 ± 0.00407158 (W 0.00275508) | 1.15409 ± 0.0040353 (W 0.00203437) |  |
| `dist_c2c_inplace_p2p/64x64x64/b1` | 6.16618 ± 0.0724754 (W 0.0101049) | 14.8388 ± 0.0219177 (W 0.0101639) |  |
| `dist_c2c_p2p/32x32x32/b1` | 0.538374 ± 0.00459952 (W 0.00281951) | 1.1827 ± 0.00241683 (W 0.00456337) |  |
| `dist_c2c_p2p/64x64x64/b1` | 6.58657 ± 0.0429785 (W 0.00968479) | 14.5361 ± 0.0261544 (W 0.00861968) |  |
| `dist_c2r_a2a/32x32x32/b1` | 0.586601 ± 0.00335787 (W 0.00273761) | 0.838162 ± 0.00201898 (W 0.0045793) |  |
| `dist_c2r_a2a/64x64x64/b1` | 5.6951 ± 0.0369163 (W 0.00809714) | 9.11393 ± 0.0601253 (W 0.00539342) |  |
| `dist_c2r_p2p/32x32x32/b1` | 0.593396 ± 0.00559157 (W 0.00297062) | 0.84877 ± 0.00688574 (W 0.00740324) |  |
| `dist_c2r_p2p/64x64x64/b1` | 5.70701 ± 0.0375138 (W 0.0104019) | 9.13817 ± 0.0514173 (W 0.00636696) |  |
| `dist_dht_a2a/32x32x32/b1` | 1.49703 ± 0.00194855 (W 0.00522871) | 0.903561 ± 0.00275244 (W 0.00160781) |  |
| `dist_dht_a2a/64x64x64/b1` | 12.9157 ± 0.088388 (W 0.0102421) | 10.0054 ± 0.052433 (W 0.00646927) |  |
| `dist_dht_inplace_a2a/32x32x32/b1` | 1.4853 ± 0.00140842 (W 0.00712705) | 0.896601 ± 0.00536686 (W 0.00158387) |  |
| `dist_dht_inplace_a2a/64x64x64/b1` | 12.7495 ± 0.0553797 (W 0.00949196) | 9.88898 ± 0.0670841 (W 0.00597022) |  |
| `dist_dht_inplace_p2p/32x32x32/b1` | 1.489 ± 0.00644292 (W 0.00739485) | 0.897132 ± 0.00373914 (W 0.001535) |  |
| `dist_dht_inplace_p2p/64x64x64/b1` | 12.7622 ± 0.0546478 (W 0.00785636) | 9.87372 ± 0.0500252 (W 0.0069511) |  |
| `dist_dht_p2p/32x32x32/b1` | 1.50593 ± 0.0114839 (W 0.00680537) | 0.911917 ± 0.00555391 (W 0.0022101) |  |
| `dist_dht_p2p/64x64x64/b1` | 12.9135 ± 0.0923623 (W 0.00872514) | 10.018 ± 0.0374301 (W 0.00446859) |  |
| `dist_mixed_c2c_r2r_a2a/32x32x32/b1` | 1.33093 ± 0.00725449 (W 0.00228962) | 1.59299 ± 0.00356836 (W 0.0041371) |  |
| `dist_mixed_c2c_r2r_a2a/64x64x64/b1` | 13.0525 ± 0.0830947 (W 0.00612999) | 18.3968 ± 0.171178 (W 0.00631551) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/32x32x32/b1` | 1.29576 ± 0.00598198 (W 0.0023138) | 1.55833 ± 0.00470582 (W 0.00322765) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/64x64x64/b1` | 12.5519 ± 0.110312 (W 0.00527179) | 17.8369 ± 0.0952966 (W 0.00718854) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/32x32x32/b1` | 1.30116 ± 0.00509447 (W 0.00213205) | 1.5587 ± 0.00318611 (W 0.00272885) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/64x64x64/b1` | 12.5886 ± 0.0715613 (W 0.007636) | 17.8395 ± 0.105195 (W 0.0106515) |  |
| `dist_mixed_c2c_r2r_p2p/32x32x32/b1` | 1.34054 ± 0.00746774 (W 0.00219965) | 1.60567 ± 0.00585916 (W 0.00371651) |  |
| `dist_mixed_c2c_r2r_p2p/64x64x64/b1` | 13.0595 ± 0.136891 (W 0.00856212) | 18.3899 ± 0.134076 (W 0.00623928) |  |
| `dist_mixed_r2c_r2r_a2a/32x32x32/b1` | 0.637291 ± 0.00385468 (W 0.00265303) | 0.874157 ± 0.00278046 (W 0.00467137) |  |
| `dist_mixed_r2c_r2r_a2a/64x64x64/b1` | 5.45007 ± 0.0452342 (W 0.00642454) | 8.12678 ± 0.125205 (W 0.00600021) |  |
| `dist_mixed_r2c_r2r_p2p/32x32x32/b1` | 0.642664 ± 0.00368132 (W 0.00284515) | 0.872767 ± 0.00256559 (W 0.00576809) |  |
| `dist_mixed_r2c_r2r_p2p/64x64x64/b1` | 5.44094 ± 0.0420755 (W 0.00749364) | 8.14715 ± 0.128085 (W 0.00549445) |  |
| `dist_r2c_a2a/32x32x32/b1` | 0.450196 ± 0.00332102 (W 0.0026691) | 0.702627 ± 0.00200105 (W 0.00259175) |  |
| `dist_r2c_a2a/64x64x64/b1` | 3.95752 ± 0.0309783 (W 0.00656557) | 7.08385 ± 0.0182027 (W 0.00473637) |  |
| `dist_r2c_p2p/32x32x32/b1` | 0.46045 ± 0.00834124 (W 0.00270622) | 0.70622 ± 0.00163959 (W 0.00275547) |  |
| `dist_r2c_p2p/64x64x64/b1` | 3.97006 ± 0.0323183 (W 0.004504) | 7.09956 ± 0.0131562 (W 0.00634351) |  |
| `dist_r2r_dct2_a2a/32x32x32/b1` | 1.50651 ± 0.0140428 (W 0.00271824) | 1.17054 ± 0.00112552 (W 0.00296093) |  |
| `dist_r2r_dct2_a2a/64x64x64/b1` | 13.2342 ± 0.187774 (W 0.00531506) | 11.4641 ± 0.0494369 (W 0.00834962) |  |
| `dist_r2r_dct2_p2p/32x32x32/b1` | 1.50166 ± 0.0129266 (W 0.00283873) | 1.17615 ± 0.00173105 (W 0.00287595) |  |
| `dist_r2r_dct2_p2p/64x64x64/b1` | 13.1249 ± 0.226353 (W 0.00597471) | 11.4685 ± 0.0698102 (W 0.00784618) | `!` between-start range over 5% |
| `dist_r2r_inplace_a2a/32x32x32/b1` | 1.47291 ± 0.0100108 (W 0.00257499) | 1.1604 ± 0.00569523 (W 0.00258694) |  |
| `dist_r2r_inplace_a2a/64x64x64/b1` | 12.8298 ± 0.142372 (W 0.00551826) | 11.2922 ± 0.0396718 (W 0.00757117) |  |
| `dist_r2r_inplace_p2p/32x32x32/b1` | 1.47735 ± 0.0107782 (W 0.00260107) | 1.16531 ± 0.0202579 (W 0.00251475) | `!` between-start range over 5% |
| `dist_r2r_inplace_p2p/64x64x64/b1` | 12.8674 ± 0.210049 (W 0.00584382) | 11.3247 ± 0.1238 (W 0.00946782) | `!` between-start range over 5% |

## dist-3d, f32, 4T (CPU 16-19, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_a2a/32x32x32/b1` | 0.19631 ± 0.00182996 (W 0.00350663) | 0.359604 ± 0.00172819 (W 0.00470738) |  |
| `dist_c2c_a2a/64x64x64/b1` | 1.41904 ± 0.0175245 (W 0.0036473) | 3.45606 ± 0.0105811 (W 0.00735689) |  |
| `dist_c2c_inplace_a2a/32x32x32/b1` | 0.190159 ± 0.00188482 (W 0.00176434) | 0.354217 ± 0.00124447 (W 0.00293113) |  |
| `dist_c2c_inplace_a2a/64x64x64/b1` | 1.32233 ± 0.0160027 (W 0.00309557) | 3.54926 ± 0.00694125 (W 0.00594071) |  |
| `dist_c2c_inplace_p2p/32x32x32/b1` | 0.190832 ± 0.00135675 (W 0.00188) | 0.355884 ± 0.00161455 (W 0.00311718) |  |
| `dist_c2c_inplace_p2p/64x64x64/b1` | 1.32395 ± 0.0161985 (W 0.00372334) | 3.55392 ± 0.00584967 (W 0.00487221) |  |
| `dist_c2c_p2p/32x32x32/b1` | 0.198357 ± 0.0015619 (W 0.00200478) | 0.360293 ± 0.00613315 (W 0.0025057) | `!` between-start range over 5% |
| `dist_c2c_p2p/64x64x64/b1` | 1.40362 ± 0.0196668 (W 0.00434779) | 3.45851 ± 0.00766564 (W 0.00949248) |  |
| `dist_c2r_a2a/32x32x32/b1` | 0.220831 ± 0.00136201 (W 0.00232466) | 0.286554 ± 0.000865789 (W 0.00266361) |  |
| `dist_c2r_a2a/64x64x64/b1` | 1.37063 ± 0.00565594 (W 0.00400516) | 2.27228 ± 0.00510482 (W 0.00421532) |  |
| `dist_c2r_p2p/32x32x32/b1` | 0.221063 ± 0.00146292 (W 0.00218144) | 0.288195 ± 0.00128766 (W 0.00235158) |  |
| `dist_c2r_p2p/64x64x64/b1` | 1.37091 ± 0.00883937 (W 0.00484493) | 2.27409 ± 0.00508419 (W 0.00437009) |  |
| `dist_dht_a2a/32x32x32/b1` | 0.4234 ± 0.0192468 (W 0.00334518) | 0.271177 ± 0.0012805 (W 0.0025096) | `!` between-start range over 5% |
| `dist_dht_a2a/64x64x64/b1` | 3.1931 ± 0.00555675 (W 0.00947973) | 2.46268 ± 0.0113499 (W 0.00688183) |  |
| `dist_dht_inplace_a2a/32x32x32/b1` | 0.418067 ± 0.00371463 (W 0.00305467) | 0.269218 ± 0.00215023 (W 0.00200738) |  |
| `dist_dht_inplace_a2a/64x64x64/b1` | 3.16696 ± 0.0106226 (W 0.0119244) | 2.41648 ± 0.030599 (W 0.00496698) |  |
| `dist_dht_inplace_p2p/32x32x32/b1` | 0.416941 ± 0.00467767 (W 0.00323233) | 0.269419 ± 0.00156998 (W 0.00211294) |  |
| `dist_dht_inplace_p2p/64x64x64/b1` | 3.1646 ± 0.0112997 (W 0.00865024) | 2.42214 ± 0.069736 (W 0.00533675) | `!` between-start range over 5% |
| `dist_dht_p2p/32x32x32/b1` | 0.4205 ± 0.00325552 (W 0.00272759) | 0.271574 ± 0.000894812 (W 0.00211457) |  |
| `dist_dht_p2p/64x64x64/b1` | 3.20022 ± 0.00444657 (W 0.0129173) | 2.45815 ± 0.0067909 (W 0.00597915) |  |
| `dist_mixed_c2c_r2r_a2a/32x32x32/b1` | 0.415755 ± 0.00219362 (W 0.00381926) | 0.480201 ± 0.00280745 (W 0.00436114) |  |
| `dist_mixed_c2c_r2r_a2a/64x64x64/b1` | 3.12155 ± 0.0390739 (W 0.00645135) | 4.49407 ± 0.176391 (W 0.0131908) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_a2a/32x32x32/b1` | 0.402406 ± 0.00189005 (W 0.00297751) | 0.469756 ± 0.00218485 (W 0.00301475) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/64x64x64/b1` | 3.02982 ± 0.0515688 (W 0.00452585) | 4.36332 ± 0.00850765 (W 0.00506387) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_p2p/32x32x32/b1` | 0.404546 ± 0.00156608 (W 0.00295456) | 0.470136 ± 0.00104532 (W 0.00319029) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/64x64x64/b1` | 3.02275 ± 0.0250601 (W 0.00516903) | 4.37545 ± 0.0131932 (W 0.018007) |  |
| `dist_mixed_c2c_r2r_p2p/32x32x32/b1` | 0.414859 ± 0.00267013 (W 0.00315579) | 0.482043 ± 0.00171149 (W 0.0031033) |  |
| `dist_mixed_c2c_r2r_p2p/64x64x64/b1` | 3.12972 ± 0.0312855 (W 0.00563031) | 4.48625 ± 0.0295651 (W 0.0112551) |  |
| `dist_mixed_r2c_r2r_a2a/32x32x32/b1` | 0.237913 ± 0.00250636 (W 0.0023721) | 0.297187 ± 0.000984332 (W 0.00221984) |  |
| `dist_mixed_r2c_r2r_a2a/64x64x64/b1` | 1.3872 ± 0.0114378 (W 0.00341408) | 2.08232 ± 0.0131745 (W 0.00300929) |  |
| `dist_mixed_r2c_r2r_p2p/32x32x32/b1` | 0.238335 ± 0.00165154 (W 0.0018474) | 0.295918 ± 0.000737244 (W 0.00295778) |  |
| `dist_mixed_r2c_r2r_p2p/64x64x64/b1` | 1.38069 ± 0.0114446 (W 0.00439849) | 2.07963 ± 0.0163526 (W 0.0031737) |  |
| `dist_r2c_a2a/32x32x32/b1` | 0.174817 ± 0.000868313 (W 0.00184729) | 0.241469 ± 0.00130223 (W 0.00239276) |  |
| `dist_r2c_a2a/64x64x64/b1` | 0.981874 ± 0.00845931 (W 0.00176997) | 1.79531 ± 0.00521926 (W 0.00370869) |  |
| `dist_r2c_p2p/32x32x32/b1` | 0.175951 ± 0.000891538 (W 0.00165928) | 0.24287 ± 0.000828905 (W 0.00244899) |  |
| `dist_r2c_p2p/64x64x64/b1` | 0.984326 ± 0.00799499 (W 0.00244497) | 1.79718 ± 0.00279996 (W 0.0031882) |  |
| `dist_r2r_dct2_a2a/32x32x32/b1` | 0.431754 ± 0.00824762 (W 0.0026449) | 0.336239 ± 0.0268986 (W 0.00217921) | `!` between-start range over 5% |
| `dist_r2r_dct2_a2a/64x64x64/b1` | 3.36443 ± 0.099799 (W 0.0128832) | 2.81962 ± 0.0988818 (W 0.0052018) | `!` between-start range over 5% |
| `dist_r2r_dct2_p2p/32x32x32/b1` | 0.423579 ± 0.00575904 (W 0.00243519) | 0.337371 ± 0.0267345 (W 0.00218825) | `!` between-start range over 5% |
| `dist_r2r_dct2_p2p/64x64x64/b1` | 3.34594 ± 0.0453334 (W 0.00756982) | 2.82124 ± 0.10174 (W 0.00568683) | `!` between-start range over 5% |
| `dist_r2r_inplace_a2a/32x32x32/b1` | 0.428384 ± 0.00768786 (W 0.00210087) | 0.33573 ± 0.0259273 (W 0.00250146) | `!` between-start range over 5% |
| `dist_r2r_inplace_a2a/64x64x64/b1` | 3.28046 ± 0.0462397 (W 0.00951913) | 2.77384 ± 0.0965321 (W 0.00671638) | `!` between-start range over 5% |
| `dist_r2r_inplace_p2p/32x32x32/b1` | 0.421675 ± 0.00640162 (W 0.00258067) | 0.336164 ± 0.0261928 (W 0.00254741) | `!` between-start range over 5% |
| `dist_r2r_inplace_p2p/64x64x64/b1` | 3.30636 ± 0.0491403 (W 0.0100403) | 2.77307 ± 0.100947 (W 0.00737831) | `!` between-start range over 5% |

## dist-3d, f32, 6T (CPU 16-21, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_a2a/32x32x32/b1` | 0.175893 ± 0.00255157 (W 0.00408481) | 0.288022 ± 0.00226981 (W 0.00575456) |  |
| `dist_c2c_a2a/64x64x64/b1` | 1.01967 ± 0.00396891 (W 0.0020889) | 2.41222 ± 0.0053976 (W 0.00341918) |  |
| `dist_c2c_inplace_a2a/32x32x32/b1` | 0.16941 ± 0.00170757 (W 0.00348192) | 0.282671 ± 0.00278228 (W 0.00269799) |  |
| `dist_c2c_inplace_a2a/64x64x64/b1` | 0.965408 ± 0.00643762 (W 0.00131343) | 2.4732 ± 0.00656043 (W 0.00284857) |  |
| `dist_c2c_inplace_p2p/32x32x32/b1` | 0.16904 ± 0.000917363 (W 0.00186004) | 0.28175 ± 0.00101914 (W 0.00241646) |  |
| `dist_c2c_inplace_p2p/64x64x64/b1` | 0.946308 ± 0.00780448 (W 0.00307977) | 2.45038 ± 0.00462089 (W 0.00342251) |  |
| `dist_c2c_p2p/32x32x32/b1` | 0.173054 ± 0.00113183 (W 0.00257306) | 0.285787 ± 0.0010824 (W 0.00259405) |  |
| `dist_c2c_p2p/64x64x64/b1` | 0.99315 ± 0.00954028 (W 0.00241359) | 2.39047 ± 0.00708987 (W 0.00286261) |  |
| `dist_c2r_a2a/32x32x32/b1` | 0.2173 ± 0.00315715 (W 0.00330195) | 0.264641 ± 0.00342344 (W 0.00294966) |  |
| `dist_c2r_a2a/64x64x64/b1` | 1.00298 ± 0.00678372 (W 0.00415341) | 1.60144 ± 0.00977221 (W 0.00775194) |  |
| `dist_c2r_p2p/32x32x32/b1` | 0.216952 ± 0.00131782 (W 0.00204866) | 0.264378 ± 0.00110354 (W 0.00253753) |  |
| `dist_c2r_p2p/64x64x64/b1` | 0.989442 ± 0.0062656 (W 0.00361185) | 1.58875 ± 0.00956104 (W 0.00635245) |  |
| `dist_dht_a2a/32x32x32/b1` | 0.328834 ± 0.00164929 (W 0.00283167) | 0.227528 ± 0.00238914 (W 0.00277394) |  |
| `dist_dht_a2a/64x64x64/b1` | 2.17878 ± 0.00707203 (W 0.0051871) | 1.68756 ± 0.0159199 (W 0.00553842) |  |
| `dist_dht_inplace_a2a/32x32x32/b1` | 0.327374 ± 0.00235732 (W 0.00330486) | 0.225434 ± 0.00223975 (W 0.00222241) |  |
| `dist_dht_inplace_a2a/64x64x64/b1` | 2.15169 ± 0.00473615 (W 0.0051855) | 1.66027 ± 0.0175729 (W 0.00352472) |  |
| `dist_dht_inplace_p2p/32x32x32/b1` | 0.327875 ± 0.00175121 (W 0.00263533) | 0.226299 ± 0.00123937 (W 0.00208953) |  |
| `dist_dht_inplace_p2p/64x64x64/b1` | 2.14266 ± 0.00662503 (W 0.00369549) | 1.64793 ± 0.053267 (W 0.00372991) | `!` between-start range over 5% |
| `dist_dht_p2p/32x32x32/b1` | 0.329127 ± 0.00152611 (W 0.00243835) | 0.228044 ± 0.00259131 (W 0.00253024) |  |
| `dist_dht_p2p/64x64x64/b1` | 2.1684 ± 0.00666808 (W 0.00494845) | 1.67766 ± 0.0443378 (W 0.00430983) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_a2a/32x32x32/b1` | 0.341134 ± 0.00290448 (W 0.00431067) | 0.386328 ± 0.0116527 (W 0.00620058) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_a2a/64x64x64/b1` | 2.18443 ± 0.0250804 (W 0.00304135) | 3.12178 ± 0.108794 (W 0.00924618) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_a2a/32x32x32/b1` | 0.332099 ± 0.00312981 (W 0.00281678) | 0.377308 ± 0.0128414 (W 0.00385764) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_a2a/64x64x64/b1` | 2.11348 ± 0.0162967 (W 0.00223816) | 3.0479 ± 0.115066 (W 0.00375933) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_p2p/32x32x32/b1` | 0.329622 ± 0.00174081 (W 0.00233716) | 0.372419 ± 0.0118215 (W 0.00251736) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_p2p/64x64x64/b1` | 2.09032 ± 0.0182222 (W 0.00319987) | 3.00843 ± 0.0808495 (W 0.00342018) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_p2p/32x32x32/b1` | 0.338512 ± 0.00157536 (W 0.00256121) | 0.3832 ± 0.0109548 (W 0.00306021) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_p2p/64x64x64/b1` | 2.15427 ± 0.0200926 (W 0.00267957) | 3.06918 ± 0.125635 (W 0.00334845) | `!` between-start range over 5% |
| `dist_mixed_r2c_r2r_a2a/32x32x32/b1` | 0.219768 ± 0.00145156 (W 0.00270909) | 0.261218 ± 0.00507066 (W 0.00269133) | `!` between-start range over 5% |
| `dist_mixed_r2c_r2r_a2a/64x64x64/b1` | 1.00218 ± 0.00541966 (W 0.00355706) | 1.48487 ± 0.022221 (W 0.00555159) |  |
| `dist_mixed_r2c_r2r_p2p/32x32x32/b1` | 0.220475 ± 0.00103412 (W 0.00236765) | 0.261347 ± 0.00595829 (W 0.00315812) | `!` between-start range over 5% |
| `dist_mixed_r2c_r2r_p2p/64x64x64/b1` | 0.989812 ± 0.00497682 (W 0.00223831) | 1.4744 ± 0.0191878 (W 0.00380829) |  |
| `dist_r2c_a2a/32x32x32/b1` | 0.164611 ± 0.00161417 (W 0.00204365) | 0.210511 ± 0.00364876 (W 0.0022903) | `!` between-start range over 5% |
| `dist_r2c_a2a/64x64x64/b1` | 0.716775 ± 0.00679097 (W 0.00483843) | 1.28449 ± 0.0683907 (W 0.00484997) | `!` between-start range over 5% |
| `dist_r2c_p2p/32x32x32/b1` | 0.166548 ± 0.00137527 (W 0.0020101) | 0.211792 ± 0.000776089 (W 0.00266214) |  |
| `dist_r2c_p2p/64x64x64/b1` | 0.708262 ± 0.00216434 (W 0.00299567) | 1.2684 ± 0.0289967 (W 0.00371582) | `!` between-start range over 5% |
| `dist_r2r_dct2_a2a/32x32x32/b1` | 0.33023 ± 0.0025429 (W 0.00258995) | 0.273489 ± 0.000498448 (W 0.00209374) |  |
| `dist_r2r_dct2_a2a/64x64x64/b1` | 2.27245 ± 0.034659 (W 0.00572924) | 1.94758 ± 0.0106723 (W 0.0060029) |  |
| `dist_r2r_dct2_p2p/32x32x32/b1` | 0.327565 ± 0.00294881 (W 0.00251767) | 0.273702 ± 0.000804122 (W 0.00228627) |  |
| `dist_r2r_dct2_p2p/64x64x64/b1` | 2.25797 ± 0.0526843 (W 0.00358305) | 1.93834 ± 0.0277884 (W 0.00535836) | `!` between-start range over 5% |
| `dist_r2r_inplace_a2a/32x32x32/b1` | 0.328499 ± 0.00334036 (W 0.00251479) | 0.272975 ± 0.00717826 (W 0.00262675) | `!` between-start range over 5% |
| `dist_r2r_inplace_a2a/64x64x64/b1` | 2.24943 ± 0.0448339 (W 0.00471893) | 1.91924 ± 0.0187914 (W 0.00629164) | `!` between-start range over 5% |
| `dist_r2r_inplace_p2p/32x32x32/b1` | 0.325737 ± 0.00157724 (W 0.00235097) | 0.272299 ± 0.00125754 (W 0.00238082) |  |
| `dist_r2r_inplace_p2p/64x64x64/b1` | 2.25025 ± 0.0544602 (W 0.00362063) | 1.91154 ± 0.0217242 (W 0.00477005) | `!` between-start range over 5% |

## dist-3d, f64, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_a2a/32x32x32/b1` | 0.902962 ± 0.0207407 (W 0.00197287) | 2.81709 ± 0.0047444 (W 0.00337524) | `!` between-start range over 5% |
| `dist_c2c_a2a/64x64x64/b1` | 11.5828 ± 0.220169 (W 0.03372) | 46.6564 ± 0.0758469 (W 0.0421411) |  |
| `dist_c2c_inplace_a2a/32x32x32/b1` | 0.821899 ± 0.00898812 (W 0.00276383) | 2.76124 ± 0.00851713 (W 0.00304233) |  |
| `dist_c2c_inplace_a2a/64x64x64/b1` | 10.2307 ± 0.0848833 (W 0.0143947) | 48.7944 ± 0.036323 (W 0.0198765) |  |
| `dist_c2c_inplace_p2p/32x32x32/b1` | 0.835608 ± 0.00921083 (W 0.00244199) | 2.77277 ± 0.00948049 (W 0.0023189) |  |
| `dist_c2c_inplace_p2p/64x64x64/b1` | 10.2489 ± 0.072253 (W 0.0170339) | 48.8186 ± 0.0806907 (W 0.0216618) |  |
| `dist_c2c_p2p/32x32x32/b1` | 0.897839 ± 0.0192246 (W 0.00255335) | 2.8286 ± 0.00675518 (W 0.00288132) | `!` between-start range over 5% |
| `dist_c2c_p2p/64x64x64/b1` | 11.6184 ± 0.288126 (W 0.0268745) | 46.6169 ± 0.113843 (W 0.0310847) | `!` between-start range over 5% |
| `dist_c2r_a2a/32x32x32/b1` | 0.784715 ± 0.00496496 (W 0.00238537) | 1.73592 ± 0.00480947 (W 0.00347662) |  |
| `dist_c2r_a2a/64x64x64/b1` | 8.33179 ± 0.0827695 (W 0.0106774) | 23.8292 ± 0.0347263 (W 0.0126158) |  |
| `dist_c2r_p2p/32x32x32/b1` | 0.795227 ± 0.00479526 (W 0.00290016) | 1.74614 ± 0.00601387 (W 0.00262214) |  |
| `dist_c2r_p2p/64x64x64/b1` | 8.35621 ± 0.0837758 (W 0.011653) | 23.8535 ± 0.0445671 (W 0.0106766) |  |
| `dist_dht_a2a/32x32x32/b1` | 1.78014 ± 0.0149563 (W 0.0190469) | 2.11865 ± 0.0162692 (W 0.00305175) |  |
| `dist_dht_a2a/64x64x64/b1` | 16.9478 ± 0.129976 (W 0.109116) | 32.8163 ± 0.121699 (W 0.0124585) |  |
| `dist_dht_inplace_a2a/32x32x32/b1` | 1.73841 ± 0.00988126 (W 0.0163948) | 2.08175 ± 0.0135039 (W 0.00227362) |  |
| `dist_dht_inplace_a2a/64x64x64/b1` | 16.5766 ± 0.0838048 (W 0.141913) | 32.3226 ± 0.0455205 (W 0.014574) |  |
| `dist_dht_inplace_p2p/32x32x32/b1` | 1.75062 ± 0.0120713 (W 0.0201717) | 2.08958 ± 0.0158541 (W 0.00193927) |  |
| `dist_dht_inplace_p2p/64x64x64/b1` | 16.6948 ± 0.0613003 (W 0.152809) | 32.338 ± 0.127607 (W 0.00942206) |  |
| `dist_dht_p2p/32x32x32/b1` | 1.79278 ± 0.0145284 (W 0.0173423) | 2.12076 ± 0.01552 (W 0.00290806) |  |
| `dist_dht_p2p/64x64x64/b1` | 16.9755 ± 0.0665019 (W 0.128251) | 32.7392 ± 0.0813741 (W 0.0150047) |  |
| `dist_mixed_c2c_r2r_a2a/32x32x32/b1` | 1.85305 ± 0.0149529 (W 0.00250583) | 4.30526 ± 0.0147497 (W 0.00427611) |  |
| `dist_mixed_c2c_r2r_a2a/64x64x64/b1` | 19.392 ± 0.0901159 (W 0.0185672) | 64.559 ± 0.158004 (W 0.0444965) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/32x32x32/b1` | 1.78175 ± 0.0163885 (W 0.00316151) | 4.22139 ± 0.0145268 (W 0.00641258) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/64x64x64/b1` | 17.8746 ± 0.119679 (W 0.0101433) | 62.7219 ± 0.17523 (W 0.017587) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/32x32x32/b1` | 1.80235 ± 0.030662 (W 0.00261694) | 4.24961 ± 0.0215366 (W 0.00888731) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/64x64x64/b1` | 17.909 ± 0.131403 (W 0.0131059) | 62.7944 ± 0.156922 (W 0.0234531) |  |
| `dist_mixed_c2c_r2r_p2p/32x32x32/b1` | 1.83915 ± 0.0168419 (W 0.003007) | 4.36046 ± 0.0149863 (W 0.00440034) |  |
| `dist_mixed_c2c_r2r_p2p/64x64x64/b1` | 19.4043 ± 0.0581237 (W 0.0268952) | 64.4581 ± 0.110826 (W 0.0327852) |  |
| `dist_mixed_r2c_r2r_a2a/32x32x32/b1` | 0.877495 ± 0.0131042 (W 0.00228733) | 2.06968 ± 0.0368327 (W 0.00220611) | `!` between-start range over 5% |
| `dist_mixed_r2c_r2r_a2a/64x64x64/b1` | 8.34301 ± 0.0582713 (W 0.0130101) | 24.7438 ± 0.0591988 (W 0.0134658) |  |
| `dist_mixed_r2c_r2r_p2p/32x32x32/b1` | 0.883372 ± 0.0150966 (W 0.0020591) | 2.07559 ± 0.00697025 (W 0.00270615) |  |
| `dist_mixed_r2c_r2r_p2p/64x64x64/b1` | 8.362 ± 0.0634046 (W 0.0102409) | 24.7621 ± 0.0614372 (W 0.0172103) |  |
| `dist_r2c_a2a/32x32x32/b1` | 0.575763 ± 0.00320613 (W 0.00296881) | 1.51704 ± 0.0044467 (W 0.00270374) |  |
| `dist_r2c_a2a/64x64x64/b1` | 6.11435 ± 0.0735507 (W 0.0199575) | 19.8617 ± 0.0262781 (W 0.0109086) |  |
| `dist_r2c_p2p/32x32x32/b1` | 0.586386 ± 0.00316304 (W 0.0026419) | 1.52455 ± 0.00321113 (W 0.00286234) |  |
| `dist_r2c_p2p/64x64x64/b1` | 6.14511 ± 0.0833035 (W 0.0147716) | 19.8624 ± 0.0475041 (W 0.0116897) |  |
| `dist_r2r_dct2_a2a/32x32x32/b1` | 2.25618 ± 0.0708948 (W 0.00321098) | 3.02145 ± 0.0362176 (W 0.00224678) | `!` between-start range over 5% |
| `dist_r2r_dct2_a2a/64x64x64/b1` | 21.6415 ± 0.262238 (W 0.00798072) | 39.8976 ± 1.23389 (W 0.0148847) | `!` between-start range over 5% |
| `dist_r2r_dct2_p2p/32x32x32/b1` | 2.3013 ± 0.0547671 (W 0.00345664) | 3.01839 ± 0.0139814 (W 0.0027417) | `!` between-start range over 5% |
| `dist_r2r_dct2_p2p/64x64x64/b1` | 21.6642 ± 0.360918 (W 0.00937002) | 39.9077 ± 1.29907 (W 0.0125874) | `!` between-start range over 5% |
| `dist_r2r_inplace_a2a/32x32x32/b1` | 2.20663 ± 0.0134532 (W 0.00271134) | 2.98407 ± 0.0161554 (W 0.00272357) |  |
| `dist_r2r_inplace_a2a/64x64x64/b1` | 21.0684 ± 0.325376 (W 0.00630947) | 39.3757 ± 0.162197 (W 0.0109681) |  |
| `dist_r2r_inplace_p2p/32x32x32/b1` | 2.22715 ± 0.0177683 (W 0.00264692) | 2.97826 ± 0.0175342 (W 0.00221432) |  |
| `dist_r2r_inplace_p2p/64x64x64/b1` | 21.0799 ± 0.328151 (W 0.00714796) | 39.3869 ± 0.162839 (W 0.0126126) |  |

## dist-3d, f64, 4T (CPU 16-19, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_a2a/32x32x32/b1` | 0.274479 ± 0.00330622 (W 0.00230724) | 0.754868 ± 0.00169491 (W 0.00277971) |  |
| `dist_c2c_a2a/64x64x64/b1` | 2.85301 ± 0.0236444 (W 0.00912535) | 11.6848 ± 0.0275017 (W 0.0109828) |  |
| `dist_c2c_inplace_a2a/32x32x32/b1` | 0.254574 ± 0.00403516 (W 0.00201475) | 0.740599 ± 0.00240977 (W 0.00240113) | `!` between-start range over 5% |
| `dist_c2c_inplace_a2a/64x64x64/b1` | 2.44214 ± 0.0211757 (W 0.00426854) | 12.1676 ± 0.0198852 (W 0.00890315) |  |
| `dist_c2c_inplace_p2p/32x32x32/b1` | 0.255432 ± 0.00363836 (W 0.00255049) | 0.742781 ± 0.00230891 (W 0.00228795) |  |
| `dist_c2c_inplace_p2p/64x64x64/b1` | 2.44393 ± 0.0213153 (W 0.00408459) | 12.1533 ± 0.0393926 (W 0.00734129) |  |
| `dist_c2c_p2p/32x32x32/b1` | 0.274268 ± 0.00310281 (W 0.00276387) | 0.756195 ± 0.00267152 (W 0.00220934) |  |
| `dist_c2c_p2p/64x64x64/b1` | 2.84413 ± 0.0313777 (W 0.0121811) | 11.678 ± 0.0317337 (W 0.00819373) |  |
| `dist_c2r_a2a/32x32x32/b1` | 0.286145 ± 0.0026276 (W 0.00305666) | 0.534969 ± 0.00219643 (W 0.00310297) |  |
| `dist_c2r_a2a/64x64x64/b1` | 2.04812 ± 0.022863 (W 0.00231639) | 6.09011 ± 0.0209277 (W 0.0134407) |  |
| `dist_c2r_p2p/32x32x32/b1` | 0.28743 ± 0.00226231 (W 0.00328505) | 0.533 ± 0.00244244 (W 0.00317044) |  |
| `dist_c2r_p2p/64x64x64/b1` | 2.04897 ± 0.0201002 (W 0.0034799) | 6.08593 ± 0.0183709 (W 0.0138357) |  |
| `dist_dht_a2a/32x32x32/b1` | 0.528832 ± 0.00537082 (W 0.00727724) | 0.598059 ± 0.00218413 (W 0.00229021) |  |
| `dist_dht_a2a/64x64x64/b1` | 4.29994 ± 0.028336 (W 0.0577911) | 8.17617 ± 0.088078 (W 0.00874672) |  |
| `dist_dht_inplace_a2a/32x32x32/b1` | 0.52388 ± 0.0034347 (W 0.00787919) | 0.595391 ± 0.00406584 (W 0.00244397) |  |
| `dist_dht_inplace_a2a/64x64x64/b1` | 4.21468 ± 0.0293424 (W 0.0591723) | 8.08373 ± 0.149504 (W 0.00780231) | `!` between-start range over 5% |
| `dist_dht_inplace_p2p/32x32x32/b1` | 0.526144 ± 0.00343622 (W 0.00696174) | 0.593905 ± 0.00378847 (W 0.0028447) |  |
| `dist_dht_inplace_p2p/64x64x64/b1` | 4.2206 ± 0.0484318 (W 0.0578438) | 8.09388 ± 0.0263577 (W 0.00838629) |  |
| `dist_dht_p2p/32x32x32/b1` | 0.528503 ± 0.00552477 (W 0.00873686) | 0.599039 ± 0.00359218 (W 0.00254097) |  |
| `dist_dht_p2p/64x64x64/b1` | 4.26531 ± 0.0394211 (W 0.0570484) | 8.19342 ± 0.0530331 (W 0.0081946) |  |
| `dist_mixed_c2c_r2r_a2a/32x32x32/b1` | 0.525753 ± 0.00425966 (W 0.00299058) | 1.1505 ± 0.0396157 (W 0.00319124) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_a2a/64x64x64/b1` | 4.87529 ± 0.0175196 (W 0.00966139) | 16.2883 ± 0.263618 (W 0.0151106) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/32x32x32/b1` | 0.504023 ± 0.00360413 (W 0.00250556) | 1.12322 ± 0.00318284 (W 0.00332382) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/64x64x64/b1` | 4.48721 ± 0.0139748 (W 0.013569) | 15.7984 ± 0.194167 (W 0.00746517) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/32x32x32/b1` | 0.507597 ± 0.00542126 (W 0.00305517) | 1.12714 ± 0.00552991 (W 0.00263429) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/64x64x64/b1` | 4.48898 ± 0.0181124 (W 0.0102308) | 15.8279 ± 0.233324 (W 0.00851261) |  |
| `dist_mixed_c2c_r2r_p2p/32x32x32/b1` | 0.532714 ± 0.00622648 (W 0.00306155) | 1.14826 ± 0.0375166 (W 0.00335387) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_p2p/64x64x64/b1` | 4.8796 ± 0.0219098 (W 0.0106797) | 16.2316 ± 0.253491 (W 0.0125131) |  |
| `dist_mixed_r2c_r2r_a2a/32x32x32/b1` | 0.306678 ± 0.00265334 (W 0.00310261) | 0.624973 ± 0.00167262 (W 0.00314019) |  |
| `dist_mixed_r2c_r2r_a2a/64x64x64/b1` | 2.06896 ± 0.0135332 (W 0.00320575) | 6.35134 ± 0.0347317 (W 0.00665568) |  |
| `dist_mixed_r2c_r2r_p2p/32x32x32/b1` | 0.306254 ± 0.00135957 (W 0.00252275) | 0.624976 ± 0.00339724 (W 0.00304964) |  |
| `dist_mixed_r2c_r2r_p2p/64x64x64/b1` | 2.06998 ± 0.0163954 (W 0.003825) | 6.35997 ± 0.0354608 (W 0.00939617) |  |
| `dist_r2c_a2a/32x32x32/b1` | 0.217239 ± 0.0035316 (W 0.00220029) | 0.462773 ± 0.00183115 (W 0.00256633) |  |
| `dist_r2c_a2a/64x64x64/b1` | 1.45339 ± 0.0150558 (W 0.0036053) | 5.04821 ± 0.0147617 (W 0.00788185) |  |
| `dist_r2c_p2p/32x32x32/b1` | 0.217145 ± 0.00284544 (W 0.002513) | 0.46334 ± 0.00123508 (W 0.00248983) |  |
| `dist_r2c_p2p/64x64x64/b1` | 1.45365 ± 0.0136086 (W 0.00369382) | 5.05893 ± 0.0174952 (W 0.00639386) |  |
| `dist_r2r_dct2_a2a/32x32x32/b1` | 0.643245 ± 0.0125585 (W 0.00271147) | 0.826602 ± 0.0289563 (W 0.00227499) | `!` between-start range over 5% |
| `dist_r2r_dct2_a2a/64x64x64/b1` | 5.40583 ± 0.056007 (W 0.0137048) | 9.89856 ± 0.029989 (W 0.00703868) |  |
| `dist_r2r_dct2_p2p/32x32x32/b1` | 0.634489 ± 0.00719218 (W 0.00201586) | 0.82395 ± 0.00387198 (W 0.00207612) |  |
| `dist_r2r_dct2_p2p/64x64x64/b1` | 5.40146 ± 0.0509892 (W 0.012531) | 9.89581 ± 0.0257742 (W 0.00871515) |  |
| `dist_r2r_inplace_a2a/32x32x32/b1` | 0.62627 ± 0.00813841 (W 0.00237149) | 0.817217 ± 0.0195634 (W 0.00157814) | `!` between-start range over 5% |
| `dist_r2r_inplace_a2a/64x64x64/b1` | 5.28059 ± 0.058498 (W 0.00937099) | 9.82264 ± 0.118515 (W 0.00568523) |  |
| `dist_r2r_inplace_p2p/32x32x32/b1` | 0.63035 ± 0.00703231 (W 0.0025261) | 0.818099 ± 0.0192356 (W 0.00200269) | `!` between-start range over 5% |
| `dist_r2r_inplace_p2p/64x64x64/b1` | 5.27745 ± 0.0619772 (W 0.0156181) | 9.83031 ± 0.128724 (W 0.00937108) |  |

## dist-3d, f64, 6T (CPU 16-21, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_a2a/32x32x32/b1` | 0.237151 ± 0.00248623 (W 0.00246489) | 0.570687 ± 0.00227492 (W 0.00260998) |  |
| `dist_c2c_a2a/64x64x64/b1` | 1.88863 ± 0.0184484 (W 0.00815435) | 7.96577 ± 0.023788 (W 0.0149757) |  |
| `dist_c2c_inplace_a2a/32x32x32/b1` | 0.229024 ± 0.0038901 (W 0.00293344) | 0.561788 ± 0.00237592 (W 0.00259709) | `!` between-start range over 5% |
| `dist_c2c_inplace_a2a/64x64x64/b1` | 1.65032 ± 0.0280023 (W 0.00457794) | 8.33046 ± 0.0194451 (W 0.00948895) |  |
| `dist_c2c_inplace_p2p/32x32x32/b1` | 0.224757 ± 0.00332586 (W 0.00247643) | 0.559073 ± 0.00150433 (W 0.00262458) |  |
| `dist_c2c_inplace_p2p/64x64x64/b1` | 1.60908 ± 0.0312026 (W 0.00487069) | 8.29403 ± 0.0114892 (W 0.00971391) | `!` between-start range over 5% |
| `dist_c2c_p2p/32x32x32/b1` | 0.234367 ± 0.00243067 (W 0.00274042) | 0.567375 ± 0.00146481 (W 0.00237035) |  |
| `dist_c2c_p2p/64x64x64/b1` | 1.84021 ± 0.0260187 (W 0.00832753) | 7.93504 ± 0.0311736 (W 0.014382) |  |
| `dist_c2r_a2a/32x32x32/b1` | 0.273748 ± 0.00466691 (W 0.00367575) | 0.440422 ± 0.0060123 (W 0.00378231) |  |
| `dist_c2r_a2a/64x64x64/b1` | 1.47723 ± 0.00960079 (W 0.00838533) | 4.1295 ± 0.0101995 (W 0.0130437) |  |
| `dist_c2r_p2p/32x32x32/b1` | 0.267713 ± 0.00680143 (W 0.00254733) | 0.432855 ± 0.00485838 (W 0.00306185) | `!` between-start range over 5% |
| `dist_c2r_p2p/64x64x64/b1` | 1.45843 ± 0.00722512 (W 0.00367755) | 4.11005 ± 0.00754854 (W 0.00848951) |  |
| `dist_dht_a2a/32x32x32/b1` | 0.399599 ± 0.00209542 (W 0.00586821) | 0.449819 ± 0.00413884 (W 0.0030746) |  |
| `dist_dht_a2a/64x64x64/b1` | 2.95683 ± 0.0334839 (W 0.0381333) | 5.66994 ± 0.0280115 (W 0.0145326) |  |
| `dist_dht_inplace_a2a/32x32x32/b1` | 0.396019 ± 0.00425284 (W 0.00498464) | 0.445089 ± 0.00352135 (W 0.00335128) |  |
| `dist_dht_inplace_a2a/64x64x64/b1` | 2.87728 ± 0.0325897 (W 0.0334704) | 5.61063 ± 0.0263439 (W 0.0108553) |  |
| `dist_dht_inplace_p2p/32x32x32/b1` | 0.396677 ± 0.00370927 (W 0.00530612) | 0.443074 ± 0.00316342 (W 0.00285219) |  |
| `dist_dht_inplace_p2p/64x64x64/b1` | 2.87596 ± 0.0252698 (W 0.0441999) | 5.596 ± 0.109543 (W 0.00843749) | `!` between-start range over 5% |
| `dist_dht_p2p/32x32x32/b1` | 0.395219 ± 0.00243998 (W 0.005535) | 0.447259 ± 0.00269741 (W 0.00264188) |  |
| `dist_dht_p2p/64x64x64/b1` | 2.89417 ± 0.015285 (W 0.036962) | 5.67513 ± 0.0876423 (W 0.0068367) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_a2a/32x32x32/b1` | 0.424472 ± 0.00597288 (W 0.00288422) | 0.851574 ± 0.0474009 (W 0.00302408) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_a2a/64x64x64/b1` | 3.33543 ± 0.0126038 (W 0.00729727) | 11.1898 ± 0.217013 (W 0.0116891) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/32x32x32/b1` | 0.411845 ± 0.0039133 (W 0.00279343) | 0.837498 ± 0.00750357 (W 0.00272263) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/64x64x64/b1` | 3.07403 ± 0.0321659 (W 0.0081136) | 10.8955 ± 0.242766 (W 0.0108044) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_p2p/32x32x32/b1` | 0.409829 ± 0.00356454 (W 0.00276335) | 0.834256 ± 0.0063809 (W 0.002072) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/64x64x64/b1` | 3.0318 ± 0.0465818 (W 0.00983817) | 10.8119 ± 0.098295 (W 0.0294166) |  |
| `dist_mixed_c2c_r2r_p2p/32x32x32/b1` | 0.425313 ± 0.00408997 (W 0.00238826) | 0.851044 ± 0.0347206 (W 0.00214319) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_p2p/64x64x64/b1` | 3.29689 ± 0.0162467 (W 0.00798721) | 11.0927 ± 0.0863928 (W 0.0131002) |  |
| `dist_mixed_r2c_r2r_a2a/32x32x32/b1` | 0.269574 ± 0.00214852 (W 0.00302183) | 0.488045 ± 0.00604114 (W 0.0037105) |  |
| `dist_mixed_r2c_r2r_a2a/64x64x64/b1` | 1.4554 ± 0.0106928 (W 0.00438293) | 4.40411 ± 0.0231986 (W 0.0203346) |  |
| `dist_mixed_r2c_r2r_p2p/32x32x32/b1` | 0.267475 ± 0.00163436 (W 0.00251681) | 0.48678 ± 0.00665891 (W 0.00266803) |  |
| `dist_mixed_r2c_r2r_p2p/64x64x64/b1` | 1.44897 ± 0.00871704 (W 0.00433985) | 4.36589 ± 0.0122674 (W 0.00634967) |  |
| `dist_r2c_a2a/32x32x32/b1` | 0.195806 ± 0.00197166 (W 0.00226578) | 0.363321 ± 0.00140031 (W 0.00244648) |  |
| `dist_r2c_a2a/64x64x64/b1` | 1.02784 ± 0.00654481 (W 0.00468546) | 3.46338 ± 0.0122417 (W 0.00966148) |  |
| `dist_r2c_p2p/32x32x32/b1` | 0.196433 ± 0.00105461 (W 0.00209747) | 0.364654 ± 0.00132208 (W 0.00287879) |  |
| `dist_r2c_p2p/64x64x64/b1` | 1.01477 ± 0.00956462 (W 0.00251095) | 3.44217 ± 0.00749608 (W 0.00631316) |  |
| `dist_r2r_dct2_a2a/32x32x32/b1` | 0.473911 ± 0.00600131 (W 0.00325972) | 0.604086 ± 0.00337327 (W 0.00234142) |  |
| `dist_r2r_dct2_a2a/64x64x64/b1` | 3.68359 ± 0.0518382 (W 0.00969039) | 6.8821 ± 0.0312382 (W 0.0128928) |  |
| `dist_r2r_dct2_p2p/32x32x32/b1` | 0.472243 ± 0.00727209 (W 0.00234384) | 0.602067 ± 0.00377356 (W 0.00233387) |  |
| `dist_r2r_dct2_p2p/64x64x64/b1` | 3.6408 ± 0.0520468 (W 0.0120467) | 6.8558 ± 0.0209446 (W 0.00660391) |  |
| `dist_r2r_inplace_a2a/32x32x32/b1` | 0.469233 ± 0.00542379 (W 0.00268022) | 0.599888 ± 0.00202084 (W 0.00301167) |  |
| `dist_r2r_inplace_a2a/64x64x64/b1` | 3.58135 ± 0.0828622 (W 0.0104913) | 6.8016 ± 0.0331744 (W 0.0103807) | `!` between-start range over 5% |
| `dist_r2r_inplace_p2p/32x32x32/b1` | 0.468305 ± 0.00321646 (W 0.00261943) | 0.598846 ± 0.0271295 (W 0.00267932) | `!` between-start range over 5% |
| `dist_r2r_inplace_p2p/64x64x64/b1` | 3.56981 ± 0.0800226 (W 0.0116373) | 6.77819 ± 0.0226615 (W 0.0104595) | `!` between-start range over 5% |

## dist-len1, f32, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2r_a2a/1x24x24/b1` | 0.0868415 ± 0.000227621 (W 0.000851264) | 0.083601 ± 0.000481599 (W 0.000744045) |  |
| `dist_c2r_p2p/1x24x24/b1` | 0.089658 ± 0.000458018 (W 0.00158931) | 0.087196 ± 0.000589075 (W 0.00133412) |  |
| `dist_r2c_a2a/1x24x24/b1` | 0.075475 ± 0.000190759 (W 0.00116696) | 0.071806 ± 0.000444798 (W 0.000424095) |  |
| `dist_r2c_p2p/1x24x24/b1` | 0.0775975 ± 0.000413423 (W 0.00136425) | 0.0751055 ± 0.000380785 (W 0.00123226) |  |

## dist-len1, f32, 4T (CPU 16-19, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2r_a2a/1x24x24/b1` | 0.084063 ± 0.000617801 (W 0.00120037) | 0.086381 ± 0.00126904 (W 0.000703734) |  |
| `dist_c2r_p2p/1x24x24/b1` | 0.0839975 ± 0.00086386 (W 0.00156373) | 0.086011 ± 0.00107333 (W 0.00137652) |  |
| `dist_r2c_a2a/1x24x24/b1` | 0.066437 ± 0.000731521 (W 0.00366098) | 0.0684855 ± 0.000395451 (W 0.00252883) |  |
| `dist_r2c_p2p/1x24x24/b1` | 0.0675705 ± 0.000490041 (W 0.00142395) | 0.069694 ± 0.000775712 (W 0.00181728) |  |

## dist-len1, f32, 6T (CPU 16-21, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2r_a2a/1x24x24/b1` | 0.110294 ± 0.000639361 (W 0.00170614) | 0.111886 ± 0.000590192 (W 0.00143804) |  |
| `dist_c2r_p2p/1x24x24/b1` | 0.109123 ± 0.000695188 (W 0.00175774) | 0.111976 ± 0.000542866 (W 0.00189018) |  |
| `dist_r2c_a2a/1x24x24/b1` | 0.0819155 ± 0.00139099 (W 0.00349286) | 0.0822505 ± 0.000386551 (W 0.00344225) |  |
| `dist_r2c_p2p/1x24x24/b1` | 0.0814315 ± 0.000966938 (W 0.0016018) | 0.082856 ± 0.00120215 (W 0.00199725) |  |

## dist-len1, f64, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2r_a2a/1x24x24/b1` | 0.093773 ± 0.000316816 (W 0.00113224) | 0.145224 ± 0.000308126 (W 0.00144948) |  |
| `dist_c2r_p2p/1x24x24/b1` | 0.0972475 ± 0.000579 (W 0.00125077) | 0.149208 ± 0.000330657 (W 0.00145917) |  |
| `dist_r2c_a2a/1x24x24/b1` | 0.082239 ± 0.000471848 (W 0.000766201) | 0.123864 ± 0.000386999 (W 0.00144272) |  |
| `dist_r2c_p2p/1x24x24/b1` | 0.084656 ± 0.000389944 (W 0.000894492) | 0.12662 ± 0.000459234 (W 0.00143674) |  |

## dist-len1, f64, 4T (CPU 16-19, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2r_a2a/1x24x24/b1` | 0.0886645 ± 0.000999104 (W 0.00169828) | 0.116667 ± 0.000965066 (W 0.00141492) |  |
| `dist_c2r_p2p/1x24x24/b1` | 0.088526 ± 0.00302945 (W 0.000721618) | 0.116173 ± 0.0008252 (W 0.00143188) | `!` between-start range over 5% |
| `dist_r2c_a2a/1x24x24/b1` | 0.0708865 ± 0.000514152 (W 0.000639065) | 0.093995 ± 0.000809915 (W 0.000918385) |  |
| `dist_r2c_p2p/1x24x24/b1` | 0.0709155 ± 0.000573965 (W 0.000978531) | 0.0942795 ± 0.000813894 (W 0.00059818) |  |

## dist-len1, f64, 6T (CPU 16-21, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2r_a2a/1x24x24/b1` | 0.114461 ± 0.00061351 (W 0.00195262) | 0.143841 ± 0.00109341 (W 0.00170605) |  |
| `dist_c2r_p2p/1x24x24/b1` | 0.112763 ± 0.00169617 (W 0.00178843) | 0.141566 ± 0.00169339 (W 0.00179746) |  |
| `dist_r2c_a2a/1x24x24/b1` | 0.0847835 ± 0.000647599 (W 0.00139603) | 0.101218 ± 0.00131788 (W 0.00171817) |  |
| `dist_r2c_p2p/1x24x24/b1` | 0.0852945 ± 0.000879657 (W 0.00155068) | 0.10154 ± 0.000962964 (W 0.00158107) |  |

## dist-rank9, f32, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_rank9_a2a/12x12x12/b2` | 0.059652 ± 0.000630301 (W 0.00010678) | 0.101248 ± 0.000325691 (W 0.00141897) |  |
| `dist_c2c_rank9_inplace_a2a/12x12x12/b2` | 0.056946 ± 6.40144e-05 (W 0.000465116) | 0.099316 ± 0.000399109 (W 0.00129378) |  |
| `dist_c2c_rank9_inplace_p2p/12x12x12/b2` | 0.059704 ± 0.000248886 (W 9.07517e-05) | 0.101631 ± 0.0006189 (W 0.00118684) |  |
| `dist_c2c_rank9_p2p/12x12x12/b2` | 0.062089 ± 0.0005429 (W 0.000110495) | 0.103584 ± 0.000702076 (W 0.00107178) |  |

## dist-rank9, f32, 4T (CPU 16-19, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_rank9_a2a/12x12x12/b2` | 0.058534 ± 0.000292489 (W 0.00306627) | 0.0697265 ± 0.000796735 (W 0.00275127) |  |
| `dist_c2c_rank9_inplace_a2a/12x12x12/b2` | 0.056879 ± 0.000696843 (W 0.000683708) | 0.069461 ± 0.000634872 (W 0.00126873) |  |
| `dist_c2c_rank9_inplace_p2p/12x12x12/b2` | 0.058175 ± 0.000563316 (W 0.000699954) | 0.0698455 ± 0.000725275 (W 0.000904142) |  |
| `dist_c2c_rank9_p2p/12x12x12/b2` | 0.0591345 ± 0.000554254 (W 0.000901833) | 0.070909 ± 0.000467447 (W 0.000724178) |  |

## dist-rank9, f32, 6T (CPU 16-21, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_rank9_a2a/12x12x12/b2` | 0.076618 ± 0.00133268 (W 0.00362952) | 0.0840645 ± 0.000663309 (W 0.00353302) | `!` between-start range over 5% |
| `dist_c2c_rank9_inplace_a2a/12x12x12/b2` | 0.0749735 ± 0.000565245 (W 0.00136023) | 0.0832455 ± 0.000375173 (W 0.000898588) |  |
| `dist_c2c_rank9_inplace_p2p/12x12x12/b2` | 0.075799 ± 0.000373698 (W 0.00209249) | 0.084544 ± 0.000668932 (W 0.00130912) |  |
| `dist_c2c_rank9_p2p/12x12x12/b2` | 0.076109 ± 0.00055461 (W 0.0012963) | 0.083991 ± 0.000745902 (W 0.00156746) |  |

## dist-rank9, f64, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_rank9_a2a/12x12x12/b2` | 0.076797 ± 0.00085564 (W 0.00101768) | 0.255605 ± 0.00301044 (W 0.00169879) |  |
| `dist_c2c_rank9_inplace_a2a/12x12x12/b2` | 0.073503 ± 0.00261457 (W 0.00140808) | 0.253022 ± 0.0014447 (W 0.0017976) | `!` between-start range over 5% |
| `dist_c2c_rank9_inplace_p2p/12x12x12/b2` | 0.075647 ± 0.00236643 (W 0.00136651) | 0.256105 ± 0.001116 (W 0.00187471) | `!` between-start range over 5% |
| `dist_c2c_rank9_p2p/12x12x12/b2` | 0.0796835 ± 0.000711843 (W 0.000145326) | 0.258653 ± 0.00189208 (W 0.0020302) |  |

## dist-rank9, f64, 4T (CPU 16-19, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_rank9_a2a/12x12x12/b2` | 0.071183 ± 0.000656547 (W 0.0018609) | 0.116324 ± 0.000581241 (W 0.00182464) |  |
| `dist_c2c_rank9_inplace_a2a/12x12x12/b2` | 0.0705015 ± 0.000487124 (W 0.00133679) | 0.115366 ± 0.00111463 (W 0.00173549) |  |
| `dist_c2c_rank9_inplace_p2p/12x12x12/b2` | 0.0711035 ± 0.000766643 (W 0.00174967) | 0.115885 ± 0.00111378 (W 0.00207909) |  |
| `dist_c2c_rank9_p2p/12x12x12/b2` | 0.072215 ± 0.000724585 (W 0.00166694) | 0.117349 ± 0.000550077 (W 0.00178275) |  |

## dist-rank9, f64, 6T (CPU 16-21, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_rank9_a2a/12x12x12/b2` | 0.0842085 ± 0.00052147 (W 0.00150826) | 0.114285 ± 0.000533793 (W 0.00124725) |  |
| `dist_c2c_rank9_inplace_a2a/12x12x12/b2` | 0.0836805 ± 0.000368134 (W 0.00169603) | 0.113322 ± 0.0010344 (W 0.00162792) |  |
| `dist_c2c_rank9_inplace_p2p/12x12x12/b2` | 0.083729 ± 0.000787769 (W 0.00149815) | 0.114497 ± 0.000990723 (W 0.0019428) |  |
| `dist_c2c_rank9_p2p/12x12x12/b2` | 0.0845805 ± 0.000439878 (W 0.00183116) | 0.115174 ± 0.000700218 (W 0.00186161) |  |

Repeated process sets describe observed repeatability under the recorded order schedule; they are not a paired baseline/candidate experiment and do not establish equal performance between engines.
