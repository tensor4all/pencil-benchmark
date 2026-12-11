# `pencil-distributed` on `xeon6226r-cpu`

- pencil-rs commit: `26c11b0275b19c76314bd4e845537907de28d997`
- features: `default`
- pencil-rs backend rows: `num-complex` 0.4.6 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index); `realfft` 3.5.0 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index); `rustfft` 6.4.1 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index)
- pencil-benchmark commit: `42d61e811161358bdb24cc017d5df99466f47a00`
- toolkit commit: `6f2135c9f706b75732a67ed9801458604cf7f6b3`
- measured binary SHA-256: `ecaaa624ebd585c1dbf85f4e40d294880b462f825630f80750f32f28ffa22307`
- hardware profile: `xeon6226r-cpu`
- host role: `development` — **provisional**: recorded on a development host, superseded by the measurement host's dataset
- timestamp: `2026-12-11T14:46:52.740782Z`
- timing policy: v2, median of 7 reps, priming 250 ms (time-based, identical on every row)
- guards: idle window 3 s, max busy 5.0% including SMT siblings, 3 attempts
- command: `scripts/record_run.py xeon6226r-cpu pencil-distributed --checkout /tmp/pencil-e0-formal.uajlrH/t0 --aa 8 --label e0-t0 --no-publish`
- raw data: `data/results/xeon6226r-cpu/pencil-distributed/20261211T141111Z-e0-t0/`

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
Spread guide (computed from this run's own rows): per-engine between-start range median 2.18%, worst 21.82% among cells of 1 us or more (a sub-microsecond row is timer and scheduler jitter, not kernel time); 96 of 624 engine cells exceed 5% and carry `!`; median within-process relative SD 0.35%. A cell whose `±`, `W` or between-start range (the magnitude behind `!` and `p`) is as large as the difference you are reading is not evidence of a regression.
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
| `dist_c2c_a2a/32x32x32/b1` | 0.502606 ± 0.0132585 (W 0.00322336) | 1.13731 ± 0.0102888 (W 0.00469166) | `!` between-start range over 5% |
| `dist_c2c_a2a/64x64x64/b1` | 6.48383 ± 0.0800443 (W 0.0121048) | 14.4629 ± 0.133229 (W 0.00837334) |  |
| `dist_c2c_inplace_a2a/32x32x32/b1` | 0.458008 ± 0.0117468 (W 0.00300287) | 1.10236 ± 0.00987774 (W 0.00604856) | `!` between-start range over 5% |
| `dist_c2c_inplace_a2a/64x64x64/b1` | 6.08354 ± 0.0443622 (W 0.00595111) | 14.7502 ± 0.207656 (W 0.00809128) |  |
| `dist_c2c_inplace_p2p/32x32x32/b1` | 0.459438 ± 0.00684146 (W 0.00309451) | 1.10616 ± 0.0103938 (W 0.00428889) |  |
| `dist_c2c_inplace_p2p/64x64x64/b1` | 6.09869 ± 0.0503032 (W 0.0106213) | 14.766 ± 0.206063 (W 0.0070537) |  |
| `dist_c2c_p2p/32x32x32/b1` | 0.508102 ± 0.0111623 (W 0.00307545) | 1.14541 ± 0.00923725 (W 0.00508801) | `!` between-start range over 5% |
| `dist_c2c_p2p/64x64x64/b1` | 6.49826 ± 0.067159 (W 0.00875285) | 14.46 ± 0.132114 (W 0.00964964) |  |
| `dist_c2r_a2a/32x32x32/b1` | 0.588385 ± 0.00290251 (W 0.00331751) | 0.846565 ± 0.00452596 (W 0.00497372) |  |
| `dist_c2r_a2a/64x64x64/b1` | 5.74711 ± 0.0457588 (W 0.00983424) | 9.19653 ± 0.101517 (W 0.00594141) |  |
| `dist_c2r_p2p/32x32x32/b1` | 0.596378 ± 0.00302458 (W 0.00309398) | 0.859928 ± 0.00478952 (W 0.00792483) |  |
| `dist_c2r_p2p/64x64x64/b1` | 5.75852 ± 0.0501549 (W 0.0157405) | 9.20269 ± 0.108188 (W 0.00712758) |  |
| `dist_dht_a2a/32x32x32/b1` | 1.47625 ± 0.00779833 (W 0.00284712) | 0.882919 ± 0.0014345 (W 0.00248287) |  |
| `dist_dht_a2a/64x64x64/b1` | 12.8188 ± 0.0507598 (W 0.00855559) | 10.1047 ± 0.0428277 (W 0.00820006) |  |
| `dist_dht_inplace_a2a/32x32x32/b1` | 1.46756 ± 0.0109595 (W 0.00258438) | 0.881513 ± 0.00851855 (W 0.00213342) |  |
| `dist_dht_inplace_a2a/64x64x64/b1` | 12.646 ± 0.074563 (W 0.00469684) | 9.91973 ± 0.0702522 (W 0.00547307) |  |
| `dist_dht_inplace_p2p/32x32x32/b1` | 1.47035 ± 0.0123542 (W 0.00277573) | 0.882969 ± 0.00650208 (W 0.00173971) |  |
| `dist_dht_inplace_p2p/64x64x64/b1` | 12.6579 ± 0.0744757 (W 0.00582604) | 9.93675 ± 0.0725972 (W 0.00683425) |  |
| `dist_dht_p2p/32x32x32/b1` | 1.48198 ± 0.00950022 (W 0.00318891) | 0.891204 ± 0.00336019 (W 0.00191208) |  |
| `dist_dht_p2p/64x64x64/b1` | 12.8273 ± 0.0468488 (W 0.00623488) | 10.1116 ± 0.038176 (W 0.00513006) |  |
| `dist_mixed_c2c_r2r_a2a/32x32x32/b1` | 1.29204 ± 0.00773027 (W 0.00316793) | 1.5574 ± 0.00513319 (W 0.00572859) |  |
| `dist_mixed_c2c_r2r_a2a/64x64x64/b1` | 12.9458 ± 0.0989125 (W 0.006299) | 18.2828 ± 0.737079 (W 0.00891588) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_a2a/32x32x32/b1` | 1.25664 ± 0.00725388 (W 0.00363185) | 1.51424 ± 0.00541242 (W 0.0055508) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/64x64x64/b1` | 12.4127 ± 0.132452 (W 0.0080581) | 17.7624 ± 0.0159043 (W 0.00961441) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/32x32x32/b1` | 1.2633 ± 0.00678666 (W 0.00266177) | 1.52472 ± 0.00811093 (W 0.00448015) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/64x64x64/b1` | 12.3822 ± 0.134045 (W 0.00693291) | 17.7647 ± 0.0174058 (W 0.0063958) |  |
| `dist_mixed_c2c_r2r_p2p/32x32x32/b1` | 1.30049 ± 0.00576152 (W 0.00291115) | 1.56699 ± 0.00280547 (W 0.00449384) |  |
| `dist_mixed_c2c_r2r_p2p/64x64x64/b1` | 12.9031 ± 0.118349 (W 0.00734119) | 18.2859 ± 0.0376011 (W 0.00896239) |  |
| `dist_mixed_r2c_r2r_a2a/32x32x32/b1` | 0.623771 ± 0.00659859 (W 0.00316668) | 0.864418 ± 0.00473863 (W 0.00548884) |  |
| `dist_mixed_r2c_r2r_a2a/64x64x64/b1` | 5.33834 ± 0.044447 (W 0.00596811) | 8.03528 ± 0.0356384 (W 0.00533216) |  |
| `dist_mixed_r2c_r2r_p2p/32x32x32/b1` | 0.627038 ± 0.0039332 (W 0.00280608) | 0.869085 ± 0.00586963 (W 0.00372953) |  |
| `dist_mixed_r2c_r2r_p2p/64x64x64/b1` | 5.344 ± 0.0565569 (W 0.004657) | 8.04706 ± 0.0231801 (W 0.0048838) |  |
| `dist_r2c_a2a/32x32x32/b1` | 0.436148 ± 0.00429084 (W 0.00279816) | 0.69107 ± 0.0019441 (W 0.00308736) |  |
| `dist_r2c_a2a/64x64x64/b1` | 3.86456 ± 0.0299045 (W 0.00592214) | 6.99642 ± 0.0373945 (W 0.00455427) |  |
| `dist_r2c_p2p/32x32x32/b1` | 0.438362 ± 0.00410686 (W 0.00296359) | 0.695207 ± 0.00241847 (W 0.00391022) |  |
| `dist_r2c_p2p/64x64x64/b1` | 3.88191 ± 0.0252623 (W 0.00422794) | 7.00253 ± 0.0442467 (W 0.00596959) |  |
| `dist_r2r_dct2_a2a/32x32x32/b1` | 1.44662 ± 0.0130551 (W 0.00294161) | 1.17126 ± 0.00123068 (W 0.00318292) |  |
| `dist_r2r_dct2_a2a/64x64x64/b1` | 13.1842 ± 0.377572 (W 0.00881078) | 11.48 ± 0.04243 (W 0.00878999) | `!` between-start range over 5% |
| `dist_r2r_dct2_p2p/32x32x32/b1` | 1.46502 ± 0.00489259 (W 0.00295187) | 1.17539 ± 0.0023765 (W 0.00324533) |  |
| `dist_r2r_dct2_p2p/64x64x64/b1` | 13.1653 ± 0.222187 (W 0.0100819) | 11.5119 ± 0.0891986 (W 0.0096604) |  |
| `dist_r2r_inplace_a2a/32x32x32/b1` | 1.4352 ± 0.0101143 (W 0.00280661) | 1.16381 ± 0.00245357 (W 0.00367583) |  |
| `dist_r2r_inplace_a2a/64x64x64/b1` | 13.0207 ± 0.274985 (W 0.00775576) | 11.2904 ± 0.0367728 (W 0.0107707) | `!` between-start range over 5% |
| `dist_r2r_inplace_p2p/32x32x32/b1` | 1.45742 ± 0.00884105 (W 0.0028965) | 1.16724 ± 0.00218209 (W 0.00295463) |  |
| `dist_r2r_inplace_p2p/64x64x64/b1` | 12.96 ± 0.308848 (W 0.00693376) | 11.3348 ± 0.139149 (W 0.00993311) | `!` between-start range over 5% |

## dist-3d, f32, 4T (CPU 16-19, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_a2a/32x32x32/b1` | 0.192872 ± 0.00333403 (W 0.00386145) | 0.356366 ± 0.00396515 (W 0.0070234) | `!` between-start range over 5% |
| `dist_c2c_a2a/64x64x64/b1` | 1.37094 ± 0.0124783 (W 0.00469321) | 3.42556 ± 0.00550341 (W 0.00843021) |  |
| `dist_c2c_inplace_a2a/32x32x32/b1` | 0.185231 ± 0.00155964 (W 0.00248836) | 0.350365 ± 0.00178934 (W 0.00431705) |  |
| `dist_c2c_inplace_a2a/64x64x64/b1` | 1.28002 ± 0.0322445 (W 0.00339174) | 3.51211 ± 0.00914693 (W 0.00671619) | `!` between-start range over 5% |
| `dist_c2c_inplace_p2p/32x32x32/b1` | 0.185875 ± 0.00155031 (W 0.00267231) | 0.349595 ± 0.00138705 (W 0.0028543) |  |
| `dist_c2c_inplace_p2p/64x64x64/b1` | 1.28157 ± 0.0326469 (W 0.00316188) | 3.51859 ± 0.0114566 (W 0.00767494) | `!` between-start range over 5% |
| `dist_c2c_p2p/32x32x32/b1` | 0.194733 ± 0.00258111 (W 0.00280287) | 0.355656 ± 0.00307978 (W 0.00371296) |  |
| `dist_c2c_p2p/64x64x64/b1` | 1.36658 ± 0.00895311 (W 0.00393312) | 3.43149 ± 0.0092295 (W 0.0125352) |  |
| `dist_c2r_a2a/32x32x32/b1` | 0.222067 ± 0.00222991 (W 0.00237324) | 0.289858 ± 0.00220712 (W 0.00255267) |  |
| `dist_c2r_a2a/64x64x64/b1` | 1.38154 ± 0.00488651 (W 0.00442036) | 2.27861 ± 0.00500459 (W 0.0052116) |  |
| `dist_c2r_p2p/32x32x32/b1` | 0.222247 ± 0.00224313 (W 0.00274539) | 0.29217 ± 0.00386223 (W 0.00302925) |  |
| `dist_c2r_p2p/64x64x64/b1` | 1.38147 ± 0.00464727 (W 0.00398633) | 2.28145 ± 0.113215 (W 0.00510022) | `!` between-start range over 5% |
| `dist_dht_a2a/32x32x32/b1` | 0.418177 ± 0.00291745 (W 0.00277861) | 0.269508 ± 0.000875863 (W 0.00250932) |  |
| `dist_dht_a2a/64x64x64/b1` | 3.15399 ± 0.00992244 (W 0.00853297) | 2.44764 ± 0.00953 (W 0.0033102) |  |
| `dist_dht_inplace_a2a/32x32x32/b1` | 0.413211 ± 0.00229339 (W 0.00270428) | 0.266421 ± 0.000975438 (W 0.00235767) |  |
| `dist_dht_inplace_a2a/64x64x64/b1` | 3.10693 ± 0.0116797 (W 0.00809982) | 2.41541 ± 0.00882784 (W 0.00372773) |  |
| `dist_dht_inplace_p2p/32x32x32/b1` | 0.415802 ± 0.00776731 (W 0.00303002) | 0.268838 ± 0.00158502 (W 0.00252071) | `!` between-start range over 5% |
| `dist_dht_inplace_p2p/64x64x64/b1` | 3.10761 ± 0.00929705 (W 0.00920116) | 2.40778 ± 0.00357153 (W 0.00309325) |  |
| `dist_dht_p2p/32x32x32/b1` | 0.419229 ± 0.00321659 (W 0.00308193) | 0.270919 ± 0.00227514 (W 0.00298888) |  |
| `dist_dht_p2p/64x64x64/b1` | 3.15602 ± 0.0123728 (W 0.00726928) | 2.45118 ± 0.00797795 (W 0.00513529) |  |
| `dist_mixed_c2c_r2r_a2a/32x32x32/b1` | 0.409108 ± 0.00164249 (W 0.00544951) | 0.479231 ± 0.00497228 (W 0.00531474) |  |
| `dist_mixed_c2c_r2r_a2a/64x64x64/b1` | 3.06558 ± 0.0123787 (W 0.00842644) | 4.43893 ± 0.0410669 (W 0.0125879) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/32x32x32/b1` | 0.397012 ± 0.0031572 (W 0.00357402) | 0.466135 ± 0.00262062 (W 0.00315506) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/64x64x64/b1` | 2.96231 ± 0.0253055 (W 0.00675181) | 4.33484 ± 0.0265521 (W 0.00475113) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/32x32x32/b1` | 0.398555 ± 0.00324318 (W 0.00317992) | 0.466572 ± 0.00248128 (W 0.00337554) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/64x64x64/b1` | 2.97642 ± 0.0256726 (W 0.00715363) | 4.34882 ± 0.0320639 (W 0.0205768) |  |
| `dist_mixed_c2c_r2r_p2p/32x32x32/b1` | 0.410135 ± 0.00214206 (W 0.00324289) | 0.479962 ± 0.00252124 (W 0.00317791) |  |
| `dist_mixed_c2c_r2r_p2p/64x64x64/b1` | 3.07681 ± 0.022048 (W 0.00996587) | 4.43882 ± 0.0285495 (W 0.0114874) |  |
| `dist_mixed_r2c_r2r_a2a/32x32x32/b1` | 0.235223 ± 0.00213501 (W 0.00234802) | 0.295575 ± 0.000901026 (W 0.00293778) |  |
| `dist_mixed_r2c_r2r_a2a/64x64x64/b1` | 1.35643 ± 0.00952772 (W 0.00412423) | 2.05044 ± 0.033956 (W 0.00326049) |  |
| `dist_mixed_r2c_r2r_p2p/32x32x32/b1` | 0.235891 ± 0.000893355 (W 0.0031719) | 0.296332 ± 0.000648437 (W 0.0026608) |  |
| `dist_mixed_r2c_r2r_p2p/64x64x64/b1` | 1.351 ± 0.0172426 (W 0.00363597) | 2.04706 ± 0.0130343 (W 0.00313833) |  |
| `dist_r2c_a2a/32x32x32/b1` | 0.174855 ± 0.00109888 (W 0.0020508) | 0.242106 ± 0.0010831 (W 0.00336834) |  |
| `dist_r2c_a2a/64x64x64/b1` | 0.950772 ± 0.00524161 (W 0.00303364) | 1.76332 ± 0.00552413 (W 0.00326235) |  |
| `dist_r2c_p2p/32x32x32/b1` | 0.175566 ± 0.00218321 (W 0.00250423) | 0.243632 ± 0.0019785 (W 0.00327938) |  |
| `dist_r2c_p2p/64x64x64/b1` | 0.951551 ± 0.00467314 (W 0.00240927) | 1.7612 ± 0.00399226 (W 0.00300492) |  |
| `dist_r2r_dct2_a2a/32x32x32/b1` | 0.415509 ± 0.00233531 (W 0.0027334) | 0.340813 ± 0.0258942 (W 0.00248372) | `!` between-start range over 5% |
| `dist_r2r_dct2_a2a/64x64x64/b1` | 3.29281 ± 0.0493064 (W 0.00602025) | 2.79783 ± 0.0873503 (W 0.00324391) | `!` between-start range over 5% |
| `dist_r2r_dct2_p2p/32x32x32/b1` | 0.415858 ± 0.00386145 (W 0.0028833) | 0.342407 ± 0.0258939 (W 0.00276677) | `!` between-start range over 5% |
| `dist_r2r_dct2_p2p/64x64x64/b1` | 3.28142 ± 0.0316318 (W 0.00669891) | 2.8026 ± 0.104145 (W 0.00342384) | `!` between-start range over 5% |
| `dist_r2r_inplace_a2a/32x32x32/b1` | 0.411146 ± 0.00794541 (W 0.00267017) | 0.340261 ± 0.0250735 (W 0.00259064) | `!` between-start range over 5% |
| `dist_r2r_inplace_a2a/64x64x64/b1` | 3.22472 ± 0.0321825 (W 0.00662302) | 2.78987 ± 0.0920206 (W 0.00287081) | `!` between-start range over 5% |
| `dist_r2r_inplace_p2p/32x32x32/b1` | 0.412959 ± 0.008215 (W 0.00273835) | 0.341074 ± 0.025004 (W 0.0025401) | `!` between-start range over 5% |
| `dist_r2r_inplace_p2p/64x64x64/b1` | 3.26161 ± 0.042951 (W 0.00573578) | 2.77525 ± 0.0949406 (W 0.00358539) | `!` between-start range over 5% |

## dist-3d, f32, 6T (CPU 16-21, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_a2a/32x32x32/b1` | 0.178882 ± 0.00245276 (W 0.0046131) | 0.289415 ± 0.00311008 (W 0.00555259) |  |
| `dist_c2c_a2a/64x64x64/b1` | 0.998781 ± 0.0083533 (W 0.00187949) | 2.38309 ± 0.00597584 (W 0.00337707) |  |
| `dist_c2c_inplace_a2a/32x32x32/b1` | 0.170153 ± 0.00243677 (W 0.00294173) | 0.286051 ± 0.00492558 (W 0.00290796) | `!` between-start range over 5% |
| `dist_c2c_inplace_a2a/64x64x64/b1` | 0.937958 ± 0.0112516 (W 0.00185314) | 2.44617 ± 0.00717359 (W 0.00332712) |  |
| `dist_c2c_inplace_p2p/32x32x32/b1` | 0.168289 ± 0.000934538 (W 0.00215894) | 0.280997 ± 0.0019991 (W 0.00298782) |  |
| `dist_c2c_inplace_p2p/64x64x64/b1` | 0.908511 ± 0.0106414 (W 0.00343873) | 2.42703 ± 0.00822914 (W 0.00350203) |  |
| `dist_c2c_p2p/32x32x32/b1` | 0.173891 ± 0.00135731 (W 0.00273816) | 0.284386 ± 0.000705261 (W 0.00317765) |  |
| `dist_c2c_p2p/64x64x64/b1` | 0.97121 ± 0.00922216 (W 0.00259966) | 2.36296 ± 0.00505951 (W 0.00444907) |  |
| `dist_c2r_a2a/32x32x32/b1` | 0.220121 ± 0.00413264 (W 0.00335998) | 0.267451 ± 0.0128056 (W 0.00541387) | `!` between-start range over 5% |
| `dist_c2r_a2a/64x64x64/b1` | 1.01494 ± 0.00533538 (W 0.00421005) | 1.6081 ± 0.00496008 (W 0.00567501) |  |
| `dist_c2r_p2p/32x32x32/b1` | 0.221907 ± 0.0014343 (W 0.00248213) | 0.268971 ± 0.0102411 (W 0.00268837) | `!` between-start range over 5% |
| `dist_c2r_p2p/64x64x64/b1` | 0.996725 ± 0.0345418 (W 0.00257556) | 1.59523 ± 0.0217764 (W 0.0102548) | `!` between-start range over 5% |
| `dist_dht_a2a/32x32x32/b1` | 0.334823 ± 0.003602 (W 0.00322137) | 0.229144 ± 0.0092145 (W 0.00254806) | `!` between-start range over 5% |
| `dist_dht_a2a/64x64x64/b1` | 2.14237 ± 0.00325947 (W 0.00496917) | 1.68399 ± 0.0028572 (W 0.00522986) |  |
| `dist_dht_inplace_a2a/32x32x32/b1` | 0.330259 ± 0.00282355 (W 0.00268072) | 0.229465 ± 0.0089134 (W 0.0024795) | `!` between-start range over 5% |
| `dist_dht_inplace_a2a/64x64x64/b1` | 2.11485 ± 0.00596205 (W 0.00411507) | 1.65789 ± 0.0254861 (W 0.00357214) |  |
| `dist_dht_inplace_p2p/32x32x32/b1` | 0.332209 ± 0.00248896 (W 0.00266628) | 0.229082 ± 0.00909344 (W 0.00233971) | `!` between-start range over 5% |
| `dist_dht_inplace_p2p/64x64x64/b1` | 2.10594 ± 0.00449005 (W 0.00281179) | 1.6453 ± 0.00345535 (W 0.00364688) |  |
| `dist_dht_p2p/32x32x32/b1` | 0.333533 ± 0.00209989 (W 0.00256291) | 0.229965 ± 0.00874648 (W 0.00232011) | `!` between-start range over 5% |
| `dist_dht_p2p/64x64x64/b1` | 2.13005 ± 0.00374492 (W 0.00287112) | 1.66943 ± 0.00638053 (W 0.00387381) |  |
| `dist_mixed_c2c_r2r_a2a/32x32x32/b1` | 0.341726 ± 0.00239715 (W 0.00429663) | 0.385686 ± 0.014701 (W 0.00577526) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_a2a/64x64x64/b1` | 2.13441 ± 0.0101679 (W 0.00342682) | 3.06042 ± 0.055486 (W 0.00323677) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_a2a/32x32x32/b1` | 0.331194 ± 0.00214921 (W 0.0038683) | 0.375919 ± 0.0125908 (W 0.00345004) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_a2a/64x64x64/b1` | 2.07334 ± 0.0104308 (W 0.00263858) | 3.00182 ± 0.0584042 (W 0.00315374) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_p2p/32x32x32/b1` | 0.327157 ± 0.0030384 (W 0.00274192) | 0.372813 ± 0.0176952 (W 0.00326268) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_p2p/64x64x64/b1` | 2.0522 ± 0.0156407 (W 0.00243464) | 2.99193 ± 0.0621525 (W 0.00352437) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_p2p/32x32x32/b1` | 0.335063 ± 0.00191171 (W 0.00297619) | 0.380618 ± 0.012635 (W 0.003817) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_p2p/64x64x64/b1` | 2.10392 ± 0.00598315 (W 0.00258954) | 3.04078 ± 0.109663 (W 0.00334701) | `!` between-start range over 5% |
| `dist_mixed_r2c_r2r_a2a/32x32x32/b1` | 0.220021 ± 0.0019319 (W 0.00327601) | 0.263711 ± 0.00656701 (W 0.00271178) | `!` between-start range over 5% |
| `dist_mixed_r2c_r2r_a2a/64x64x64/b1` | 0.988676 ± 0.00821205 (W 0.00334119) | 1.46837 ± 0.0242131 (W 0.00662704) |  |
| `dist_mixed_r2c_r2r_p2p/32x32x32/b1` | 0.220631 ± 0.0010844 (W 0.00220234) | 0.262553 ± 0.00658226 (W 0.0032625) | `!` between-start range over 5% |
| `dist_mixed_r2c_r2r_p2p/64x64x64/b1` | 0.97611 ± 0.00646881 (W 0.00181404) | 1.4587 ± 0.0258256 (W 0.00420051) | `!` between-start range over 5% |
| `dist_r2c_a2a/32x32x32/b1` | 0.167529 ± 0.00131247 (W 0.00328579) | 0.212952 ± 0.00807179 (W 0.00210007) | `!` between-start range over 5% |
| `dist_r2c_a2a/64x64x64/b1` | 0.700572 ± 0.00589051 (W 0.00420289) | 1.26188 ± 0.0166177 (W 0.00424354) |  |
| `dist_r2c_p2p/32x32x32/b1` | 0.167372 ± 0.00540966 (W 0.00231292) | 0.21347 ± 0.00340172 (W 0.00325471) | `!` between-start range over 5% |
| `dist_r2c_p2p/64x64x64/b1` | 0.689677 ± 0.0051638 (W 0.00369837) | 1.25328 ± 0.00830603 (W 0.00444514) |  |
| `dist_r2r_dct2_a2a/32x32x32/b1` | 0.330874 ± 0.00717382 (W 0.00281663) | 0.279725 ± 0.0197326 (W 0.00311518) | `!` between-start range over 5% |
| `dist_r2r_dct2_a2a/64x64x64/b1` | 2.20695 ± 0.0327726 (W 0.00575078) | 1.95189 ± 0.0654366 (W 0.00417423) | `!` between-start range over 5% |
| `dist_r2r_dct2_p2p/32x32x32/b1` | 0.32982 ± 0.00572378 (W 0.00255575) | 0.279353 ± 0.0202182 (W 0.00262303) | `!` between-start range over 5% |
| `dist_r2r_dct2_p2p/64x64x64/b1` | 2.19237 ± 0.027116 (W 0.00444863) | 1.92809 ± 0.0812557 (W 0.00485581) | `!` between-start range over 5% |
| `dist_r2r_inplace_a2a/32x32x32/b1` | 0.328562 ± 0.00280902 (W 0.00284149) | 0.282138 ± 0.0202748 (W 0.00426351) | `!` between-start range over 5% |
| `dist_r2r_inplace_a2a/64x64x64/b1` | 2.13944 ± 0.0502198 (W 0.00449813) | 1.91388 ± 0.0529566 (W 0.00897717) | `!` between-start range over 5% |
| `dist_r2r_inplace_p2p/32x32x32/b1` | 0.326579 ± 0.00188286 (W 0.002902) | 0.27925 ± 0.0201778 (W 0.00228767) | `!` between-start range over 5% |
| `dist_r2r_inplace_p2p/64x64x64/b1` | 2.16082 ± 0.0452424 (W 0.00300028) | 1.90102 ± 0.0753717 (W 0.00788939) | `!` between-start range over 5% |

## dist-3d, f64, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_a2a/32x32x32/b1` | 0.90313 ± 0.0341331 (W 0.00250524) | 2.82318 ± 0.00726639 (W 0.00337339) | `!` between-start range over 5% |
| `dist_c2c_a2a/64x64x64/b1` | 11.7405 ± 0.226612 (W 0.0249811) | 46.7512 ± 0.0732068 (W 0.0312094) | `!` between-start range over 5% |
| `dist_c2c_inplace_a2a/32x32x32/b1` | 0.812712 ± 0.0141319 (W 0.00285408) | 2.75948 ± 0.0145266 (W 0.00410249) |  |
| `dist_c2c_inplace_a2a/64x64x64/b1` | 10.1117 ± 0.209569 (W 0.0124074) | 48.8196 ± 0.188287 (W 0.0180155) | `!` between-start range over 5% |
| `dist_c2c_inplace_p2p/32x32x32/b1` | 0.824791 ± 0.0124327 (W 0.00264852) | 2.77026 ± 0.0137656 (W 0.00310538) |  |
| `dist_c2c_inplace_p2p/64x64x64/b1` | 10.1058 ± 0.213966 (W 0.0156447) | 48.7672 ± 0.230171 (W 0.016987) | `!` between-start range over 5% |
| `dist_c2c_p2p/32x32x32/b1` | 0.895399 ± 0.0220463 (W 0.00250079) | 2.84086 ± 0.00647823 (W 0.00422931) | `!` between-start range over 5% |
| `dist_c2c_p2p/64x64x64/b1` | 11.7129 ± 0.223985 (W 0.0277217) | 46.7345 ± 0.129333 (W 0.0317585) | `!` between-start range over 5% |
| `dist_c2r_a2a/32x32x32/b1` | 0.784239 ± 0.00761251 (W 0.00323217) | 1.73621 ± 0.00411383 (W 0.00434166) |  |
| `dist_c2r_a2a/64x64x64/b1` | 8.34432 ± 0.053209 (W 0.0137189) | 23.8388 ± 0.0185587 (W 0.0155631) |  |
| `dist_c2r_p2p/32x32x32/b1` | 0.794747 ± 0.00718639 (W 0.00325974) | 1.74425 ± 0.00664913 (W 0.00348691) |  |
| `dist_c2r_p2p/64x64x64/b1` | 8.35854 ± 0.0591975 (W 0.0125729) | 23.8767 ± 0.0347958 (W 0.0100856) |  |
| `dist_dht_a2a/32x32x32/b1` | 1.81489 ± 0.018677 (W 0.00352818) | 2.16763 ± 0.0182405 (W 0.00362141) |  |
| `dist_dht_a2a/64x64x64/b1` | 16.8617 ± 0.055382 (W 0.0111155) | 32.8107 ± 1.05924 (W 0.0171499) | `!` between-start range over 5% |
| `dist_dht_inplace_a2a/32x32x32/b1` | 1.78407 ± 0.0149436 (W 0.00229935) | 2.13603 ± 0.0312112 (W 0.00281209) |  |
| `dist_dht_inplace_a2a/64x64x64/b1` | 16.4751 ± 0.0868014 (W 0.0154247) | 32.4117 ± 0.302793 (W 0.0180803) |  |
| `dist_dht_inplace_p2p/32x32x32/b1` | 1.79014 ± 0.0155211 (W 0.00246438) | 2.14469 ± 0.0311786 (W 0.00244482) |  |
| `dist_dht_inplace_p2p/64x64x64/b1` | 16.5139 ± 0.072326 (W 0.0103229) | 32.4423 ± 0.192072 (W 0.0141043) |  |
| `dist_dht_p2p/32x32x32/b1` | 1.82395 ± 0.0180251 (W 0.00280172) | 2.17986 ± 0.016277 (W 0.00390893) |  |
| `dist_dht_p2p/64x64x64/b1` | 16.7914 ± 0.0702861 (W 0.0119997) | 32.8601 ± 0.196851 (W 0.0123102) |  |
| `dist_mixed_c2c_r2r_a2a/32x32x32/b1` | 1.90617 ± 0.0153325 (W 0.00252152) | 4.29863 ± 0.013865 (W 0.00506025) |  |
| `dist_mixed_c2c_r2r_a2a/64x64x64/b1` | 20.0593 ± 0.0917034 (W 0.0265212) | 64.4592 ± 0.125815 (W 0.0376584) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/32x32x32/b1` | 1.82971 ± 0.0216981 (W 0.00332842) | 4.21906 ± 0.0126604 (W 0.0095767) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/64x64x64/b1` | 18.6035 ± 0.0650957 (W 0.0173363) | 62.8092 ± 0.117545 (W 0.0247657) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/32x32x32/b1` | 1.848 ± 0.0174914 (W 0.00279917) | 4.23408 ± 0.0186534 (W 0.0103214) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/64x64x64/b1` | 18.6319 ± 0.0644175 (W 0.0131359) | 62.8167 ± 0.8835 (W 0.019251) |  |
| `dist_mixed_c2c_r2r_p2p/32x32x32/b1` | 1.92084 ± 0.0138377 (W 0.00229133) | 4.35253 ± 0.0417927 (W 0.0034534) |  |
| `dist_mixed_c2c_r2r_p2p/64x64x64/b1` | 20.0254 ± 0.121441 (W 0.0229493) | 64.5237 ± 1.08992 (W 0.0327745) |  |
| `dist_mixed_r2c_r2r_a2a/32x32x32/b1` | 0.869643 ± 0.00840597 (W 0.00250683) | 2.06332 ± 0.0055638 (W 0.00300438) |  |
| `dist_mixed_r2c_r2r_a2a/64x64x64/b1` | 8.36222 ± 0.0647225 (W 0.0122452) | 24.6956 ± 0.0473181 (W 0.0110097) |  |
| `dist_mixed_r2c_r2r_p2p/32x32x32/b1` | 0.87022 ± 0.0147816 (W 0.00274659) | 2.07152 ± 0.00880137 (W 0.00317617) |  |
| `dist_mixed_r2c_r2r_p2p/64x64x64/b1` | 8.3817 ± 0.0480366 (W 0.016785) | 24.7446 ± 0.0567989 (W 0.0109313) |  |
| `dist_r2c_a2a/32x32x32/b1` | 0.570032 ± 0.00425123 (W 0.0036986) | 1.51451 ± 0.00280409 (W 0.00342987) |  |
| `dist_r2c_a2a/64x64x64/b1` | 6.11517 ± 0.0690606 (W 0.0144021) | 19.8617 ± 0.0314957 (W 0.00883366) |  |
| `dist_r2c_p2p/32x32x32/b1` | 0.580312 ± 0.00705925 (W 0.00373225) | 1.52108 ± 0.00349226 (W 0.0032756) |  |
| `dist_r2c_p2p/64x64x64/b1` | 6.13278 ± 0.0597799 (W 0.01555) | 19.8755 ± 0.0328086 (W 0.0141129) |  |
| `dist_r2r_dct2_a2a/32x32x32/b1` | 2.32349 ± 0.0106104 (W 0.00389167) | 3.08989 ± 0.0177949 (W 0.00348633) |  |
| `dist_r2r_dct2_a2a/64x64x64/b1` | 21.8197 ± 0.161611 (W 0.00735802) | 40.1974 ± 0.162511 (W 0.0169842) |  |
| `dist_r2r_dct2_p2p/32x32x32/b1` | 2.32565 ± 0.0134576 (W 0.00438842) | 3.09664 ± 0.0141185 (W 0.00331702) |  |
| `dist_r2r_dct2_p2p/64x64x64/b1` | 21.8367 ± 0.1644 (W 0.00856718) | 40.189 ± 0.115646 (W 0.0121013) |  |
| `dist_r2r_inplace_a2a/32x32x32/b1` | 2.30914 ± 0.0311322 (W 0.00302932) | 3.05139 ± 0.0233702 (W 0.00264473) |  |
| `dist_r2r_inplace_a2a/64x64x64/b1` | 21.8311 ± 0.368068 (W 0.00590294) | 39.8223 ± 0.238032 (W 0.0131641) |  |
| `dist_r2r_inplace_p2p/32x32x32/b1` | 2.29428 ± 0.0302728 (W 0.00304501) | 3.06152 ± 0.0300743 (W 0.00360979) |  |
| `dist_r2r_inplace_p2p/64x64x64/b1` | 21.8467 ± 0.366315 (W 0.0086167) | 39.8414 ± 0.191956 (W 0.0122856) |  |

## dist-3d, f64, 4T (CPU 16-19, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_a2a/32x32x32/b1` | 0.276399 ± 0.0018798 (W 0.00301159) | 0.760938 ± 0.00215112 (W 0.00316615) |  |
| `dist_c2c_a2a/64x64x64/b1` | 2.86867 ± 0.0196982 (W 0.0103643) | 11.691 ± 0.0286277 (W 0.0131389) |  |
| `dist_c2c_inplace_a2a/32x32x32/b1` | 0.257773 ± 0.00183491 (W 0.00240658) | 0.746136 ± 0.00358551 (W 0.00222462) |  |
| `dist_c2c_inplace_a2a/64x64x64/b1` | 2.44043 ± 0.0326056 (W 0.00627992) | 12.1878 ± 0.0298047 (W 0.0076201) |  |
| `dist_c2c_inplace_p2p/32x32x32/b1` | 0.258396 ± 0.00150486 (W 0.00326743) | 0.746618 ± 0.00296256 (W 0.00245962) |  |
| `dist_c2c_inplace_p2p/64x64x64/b1` | 2.44169 ± 0.0302104 (W 0.00597309) | 12.179 ± 0.02614 (W 0.0106726) |  |
| `dist_c2c_p2p/32x32x32/b1` | 0.276882 ± 0.00166317 (W 0.00315627) | 0.761291 ± 0.00128668 (W 0.00327577) |  |
| `dist_c2c_p2p/64x64x64/b1` | 2.87244 ± 0.0158934 (W 0.0119307) | 11.6951 ± 0.0398627 (W 0.0115905) |  |
| `dist_c2r_a2a/32x32x32/b1` | 0.289347 ± 0.00729257 (W 0.00308631) | 0.538925 ± 0.00223075 (W 0.00346654) | `!` between-start range over 5% |
| `dist_c2r_a2a/64x64x64/b1` | 2.03878 ± 0.0100606 (W 0.002595) | 6.0824 ± 0.0105574 (W 0.0122124) |  |
| `dist_c2r_p2p/32x32x32/b1` | 0.290319 ± 0.00531865 (W 0.00289178) | 0.537122 ± 0.00273963 (W 0.00313903) | `!` between-start range over 5% |
| `dist_c2r_p2p/64x64x64/b1` | 2.03929 ± 0.00889323 (W 0.00243268) | 6.08735 ± 0.0123599 (W 0.00855262) |  |
| `dist_dht_a2a/32x32x32/b1` | 0.521348 ± 0.00381986 (W 0.00320251) | 0.607681 ± 0.00201296 (W 0.00284133) |  |
| `dist_dht_a2a/64x64x64/b1` | 4.14298 ± 0.0164901 (W 0.011998) | 8.22436 ± 0.0271809 (W 0.0101796) |  |
| `dist_dht_inplace_a2a/32x32x32/b1` | 0.521915 ± 0.00461473 (W 0.00297458) | 0.603098 ± 0.0244214 (W 0.0030579) | `!` between-start range over 5% |
| `dist_dht_inplace_a2a/64x64x64/b1` | 4.10622 ± 0.0263915 (W 0.0121105) | 8.15684 ± 0.054692 (W 0.00735293) |  |
| `dist_dht_inplace_p2p/32x32x32/b1` | 0.522165 ± 0.00531539 (W 0.00323333) | 0.603683 ± 0.0236934 (W 0.00257295) | `!` between-start range over 5% |
| `dist_dht_inplace_p2p/64x64x64/b1` | 4.07884 ± 0.0171853 (W 0.0104537) | 8.15705 ± 0.0331837 (W 0.00734093) |  |
| `dist_dht_p2p/32x32x32/b1` | 0.523225 ± 0.0027666 (W 0.00389578) | 0.609557 ± 0.0028004 (W 0.0029473) |  |
| `dist_dht_p2p/64x64x64/b1` | 4.13288 ± 0.0199198 (W 0.0137358) | 8.22952 ± 0.0257968 (W 0.00780433) |  |
| `dist_mixed_c2c_r2r_a2a/32x32x32/b1` | 0.545552 ± 0.00466522 (W 0.00315713) | 1.14878 ± 0.0039273 (W 0.00293401) |  |
| `dist_mixed_c2c_r2r_a2a/64x64x64/b1` | 5.07681 ± 0.0292161 (W 0.0130525) | 16.2704 ± 0.0292972 (W 0.0135578) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/32x32x32/b1` | 0.52893 ± 0.00562561 (W 0.00360121) | 1.12505 ± 0.00396257 (W 0.00283232) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/64x64x64/b1` | 4.64445 ± 0.0286472 (W 0.0077236) | 15.7702 ± 0.0189963 (W 0.0108219) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/32x32x32/b1` | 0.528133 ± 0.00553597 (W 0.00340009) | 1.1256 ± 0.00682829 (W 0.00241248) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/64x64x64/b1` | 4.65109 ± 0.0273599 (W 0.00960701) | 15.7959 ± 0.340916 (W 0.0113243) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_p2p/32x32x32/b1` | 0.550064 ± 0.00807124 (W 0.00332894) | 1.15237 ± 0.0354143 (W 0.00338508) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_p2p/64x64x64/b1` | 5.07691 ± 0.026583 (W 0.0109494) | 16.2483 ± 0.10218 (W 0.0174302) |  |
| `dist_mixed_r2c_r2r_a2a/32x32x32/b1` | 0.308574 ± 0.00278802 (W 0.00325546) | 0.626167 ± 0.00227997 (W 0.00311632) |  |
| `dist_mixed_r2c_r2r_a2a/64x64x64/b1` | 2.06917 ± 0.0140153 (W 0.00338899) | 6.34809 ± 0.0895373 (W 0.00621734) |  |
| `dist_mixed_r2c_r2r_p2p/32x32x32/b1` | 0.308449 ± 0.00331423 (W 0.0035653) | 0.625178 ± 0.00137658 (W 0.0031177) |  |
| `dist_mixed_r2c_r2r_p2p/64x64x64/b1` | 2.07738 ± 0.0140433 (W 0.00375694) | 6.345 ± 0.0964694 (W 0.00763814) |  |
| `dist_r2c_a2a/32x32x32/b1` | 0.219193 ± 0.00161383 (W 0.00231093) | 0.466862 ± 0.00201196 (W 0.00296833) |  |
| `dist_r2c_a2a/64x64x64/b1` | 1.4538 ± 0.0154605 (W 0.00433634) | 5.05262 ± 0.0172203 (W 0.004738) |  |
| `dist_r2c_p2p/32x32x32/b1` | 0.219923 ± 0.00181955 (W 0.00245208) | 0.466086 ± 0.000943362 (W 0.00310157) |  |
| `dist_r2c_p2p/64x64x64/b1` | 1.45235 ± 0.0140767 (W 0.00436618) | 5.0539 ± 0.0137943 (W 0.00726268) |  |
| `dist_r2r_dct2_a2a/32x32x32/b1` | 0.659535 ± 0.00932148 (W 0.0026867) | 0.841372 ± 0.00212205 (W 0.0021533) |  |
| `dist_r2r_dct2_a2a/64x64x64/b1` | 5.54855 ± 0.0444107 (W 0.011091) | 10.0884 ± 0.148603 (W 0.00725249) |  |
| `dist_r2r_dct2_p2p/32x32x32/b1` | 0.657143 ± 0.0112197 (W 0.00273334) | 0.840151 ± 0.00173611 (W 0.00210505) | `!` between-start range over 5% |
| `dist_r2r_dct2_p2p/64x64x64/b1` | 5.54868 ± 0.047442 (W 0.0137845) | 10.0872 ± 0.141483 (W 0.00950035) |  |
| `dist_r2r_inplace_a2a/32x32x32/b1` | 0.647022 ± 0.00631593 (W 0.00274722) | 0.832928 ± 0.0595054 (W 0.00194628) | `!` between-start range over 5% |
| `dist_r2r_inplace_a2a/64x64x64/b1` | 5.4593 ± 0.0571839 (W 0.0118956) | 9.98579 ± 0.0310885 (W 0.00718493) |  |
| `dist_r2r_inplace_p2p/32x32x32/b1` | 0.649915 ± 0.0076755 (W 0.00255996) | 0.833979 ± 0.0585 (W 0.00211212) | `!` between-start range over 5% |
| `dist_r2r_inplace_p2p/64x64x64/b1` | 5.46278 ± 0.055673 (W 0.0135382) | 9.98904 ± 0.026783 (W 0.00741995) |  |

## dist-3d, f64, 6T (CPU 16-21, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_a2a/32x32x32/b1` | 0.242761 ± 0.00236682 (W 0.00363761) | 0.574623 ± 0.0020204 (W 0.00383408) |  |
| `dist_c2c_a2a/64x64x64/b1` | 1.89904 ± 0.0246338 (W 0.00746798) | 7.98199 ± 0.0306275 (W 0.0139062) |  |
| `dist_c2c_inplace_a2a/32x32x32/b1` | 0.234129 ± 0.00228077 (W 0.00334036) | 0.568837 ± 0.00189172 (W 0.00341548) |  |
| `dist_c2c_inplace_a2a/64x64x64/b1` | 1.64779 ± 0.0372118 (W 0.00346796) | 8.34943 ± 0.0251419 (W 0.00950298) | `!` between-start range over 5% |
| `dist_c2c_inplace_p2p/32x32x32/b1` | 0.227712 ± 0.00351864 (W 0.00198283) | 0.562507 ± 0.00269668 (W 0.00303087) | `!` between-start range over 5% |
| `dist_c2c_inplace_p2p/64x64x64/b1` | 1.61666 ± 0.0323903 (W 0.00451327) | 8.30073 ± 0.0360941 (W 0.0104625) | `!` between-start range over 5% |
| `dist_c2c_p2p/32x32x32/b1` | 0.236635 ± 0.00258102 (W 0.00291022) | 0.571952 ± 0.00189939 (W 0.00292267) |  |
| `dist_c2c_p2p/64x64x64/b1` | 1.84631 ± 0.0251784 (W 0.00911036) | 7.95106 ± 0.0260859 (W 0.0100386) |  |
| `dist_c2r_a2a/32x32x32/b1` | 0.281365 ± 0.0066872 (W 0.00464222) | 0.451279 ± 0.00741441 (W 0.00780605) | `!` between-start range over 5% |
| `dist_c2r_a2a/64x64x64/b1` | 1.49241 ± 0.0122434 (W 0.0088927) | 4.15158 ± 0.0164628 (W 0.0146007) |  |
| `dist_c2r_p2p/32x32x32/b1` | 0.273621 ± 0.00710157 (W 0.00300478) | 0.442983 ± 0.00688379 (W 0.0034912) | `!` between-start range over 5% |
| `dist_c2r_p2p/64x64x64/b1` | 1.4656 ± 0.0158838 (W 0.00378927) | 4.11139 ± 0.0121324 (W 0.00788629) |  |
| `dist_dht_a2a/32x32x32/b1` | 0.402267 ± 0.00363938 (W 0.00382618) | 0.462796 ± 0.0030701 (W 0.00336549) |  |
| `dist_dht_a2a/64x64x64/b1` | 2.85263 ± 0.0146873 (W 0.00302356) | 5.75443 ± 0.0343925 (W 0.0144041) |  |
| `dist_dht_inplace_a2a/32x32x32/b1` | 0.400062 ± 0.00466655 (W 0.00394419) | 0.461604 ± 0.0300269 (W 0.00306138) | `!` between-start range over 5% |
| `dist_dht_inplace_a2a/64x64x64/b1` | 2.80859 ± 0.0165436 (W 0.00376583) | 5.7002 ± 0.0225858 (W 0.0112764) |  |
| `dist_dht_inplace_p2p/32x32x32/b1` | 0.396344 ± 0.00285174 (W 0.00359405) | 0.458365 ± 0.0315492 (W 0.00290952) | `!` between-start range over 5% |
| `dist_dht_inplace_p2p/64x64x64/b1` | 2.77424 ± 0.00749395 (W 0.00411426) | 5.67844 ± 0.0234423 (W 0.00779725) |  |
| `dist_dht_p2p/32x32x32/b1` | 0.400622 ± 0.00356959 (W 0.00305116) | 0.460811 ± 0.00272312 (W 0.00320372) |  |
| `dist_dht_p2p/64x64x64/b1` | 2.83003 ± 0.00945346 (W 0.00506388) | 5.74842 ± 0.100061 (W 0.00900726) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_a2a/32x32x32/b1` | 0.440716 ± 0.00660196 (W 0.00383842) | 0.856454 ± 0.0315404 (W 0.00267128) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_a2a/64x64x64/b1` | 3.44459 ± 0.0387471 (W 0.00867444) | 11.4623 ± 0.235941 (W 0.014166) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_a2a/32x32x32/b1` | 0.429466 ± 0.00235442 (W 0.00397001) | 0.840692 ± 0.00527156 (W 0.00359367) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/64x64x64/b1` | 3.19294 ± 0.0186923 (W 0.00954871) | 10.9362 ± 0.112527 (W 0.0111898) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/32x32x32/b1` | 0.423648 ± 0.00321886 (W 0.00281502) | 0.837609 ± 0.0196519 (W 0.00206996) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_p2p/64x64x64/b1` | 3.15106 ± 0.0227635 (W 0.0128112) | 10.9152 ± 0.161143 (W 0.0399391) |  |
| `dist_mixed_c2c_r2r_p2p/32x32x32/b1` | 0.43543 ± 0.00374847 (W 0.00352791) | 0.85419 ± 0.0299825 (W 0.00221383) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_p2p/64x64x64/b1` | 3.40293 ± 0.034419 (W 0.0094691) | 11.4125 ± 0.222747 (W 0.00995998) | `!` between-start range over 5% |
| `dist_mixed_r2c_r2r_a2a/32x32x32/b1` | 0.274951 ± 0.00186317 (W 0.00362477) | 0.491781 ± 0.00635602 (W 0.00351889) |  |
| `dist_mixed_r2c_r2r_a2a/64x64x64/b1` | 1.47206 ± 0.00783998 (W 0.00478938) | 4.4316 ± 0.0489196 (W 0.0121113) |  |
| `dist_mixed_r2c_r2r_p2p/32x32x32/b1` | 0.271746 ± 0.00131918 (W 0.00235308) | 0.489652 ± 0.0151413 (W 0.00270795) | `!` between-start range over 5% |
| `dist_mixed_r2c_r2r_p2p/64x64x64/b1` | 1.45359 ± 0.00705116 (W 0.00374611) | 4.38159 ± 0.0506208 (W 0.00986837) |  |
| `dist_r2c_a2a/32x32x32/b1` | 0.201228 ± 0.00149197 (W 0.00301886) | 0.369158 ± 0.00228365 (W 0.00295282) |  |
| `dist_r2c_a2a/64x64x64/b1` | 1.03857 ± 0.00980934 (W 0.00333493) | 3.47615 ± 0.0181995 (W 0.00657936) |  |
| `dist_r2c_p2p/32x32x32/b1` | 0.201006 ± 0.00152818 (W 0.00254331) | 0.368772 ± 0.00107069 (W 0.00270961) |  |
| `dist_r2c_p2p/64x64x64/b1` | 1.02341 ± 0.00633166 (W 0.00243795) | 3.45047 ± 0.00499863 (W 0.00659841) |  |
| `dist_r2r_dct2_a2a/32x32x32/b1` | 0.493857 ± 0.00901355 (W 0.0037882) | 0.622761 ± 0.00281734 (W 0.0035081) | `!` between-start range over 5% |
| `dist_r2r_dct2_a2a/64x64x64/b1` | 3.77646 ± 0.0598971 (W 0.0160391) | 6.99227 ± 0.0587643 (W 0.00992413) |  |
| `dist_r2r_dct2_p2p/32x32x32/b1` | 0.493375 ± 0.00389687 (W 0.00302832) | 0.619932 ± 0.017895 (W 0.00283271) | `!` between-start range over 5% |
| `dist_r2r_dct2_p2p/64x64x64/b1` | 3.75965 ± 0.0547424 (W 0.0109457) | 6.97461 ± 0.0623573 (W 0.00903683) |  |
| `dist_r2r_inplace_a2a/32x32x32/b1` | 0.486677 ± 0.00261893 (W 0.00268819) | 0.616993 ± 0.00360573 (W 0.00319585) |  |
| `dist_r2r_inplace_a2a/64x64x64/b1` | 3.70887 ± 0.0392847 (W 0.00951271) | 6.9288 ± 0.0208029 (W 0.00953368) |  |
| `dist_r2r_inplace_p2p/32x32x32/b1` | 0.483344 ± 0.00348276 (W 0.00284965) | 0.616602 ± 0.0383957 (W 0.00279085) | `!` between-start range over 5% |
| `dist_r2r_inplace_p2p/64x64x64/b1` | 3.68128 ± 0.0397369 (W 0.010302) | 6.89787 ± 0.0217 (W 0.00714922) |  |

## dist-len1, f32, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2r_a2a/1x24x24/b1` | 0.0863055 ± 0.000414788 (W 0.00185987) | 0.083809 ± 0.000355012 (W 0.000449437) |  |
| `dist_c2r_p2p/1x24x24/b1` | 0.089905 ± 0.00101667 (W 0.00134955) | 0.0878805 ± 0.00103391 (W 0.00169771) |  |
| `dist_r2c_a2a/1x24x24/b1` | 0.0759895 ± 0.000315697 (W 0.0014735) | 0.0723415 ± 0.000385387 (W 0.00027369) |  |
| `dist_r2c_p2p/1x24x24/b1` | 0.078736 ± 0.000409011 (W 0.00108651) | 0.07582 ± 0.000528752 (W 0.00146222) |  |

## dist-len1, f32, 4T (CPU 16-19, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2r_a2a/1x24x24/b1` | 0.084133 ± 0.000994318 (W 0.00107621) | 0.0861325 ± 0.000427094 (W 0.00108972) |  |
| `dist_c2r_p2p/1x24x24/b1` | 0.083889 ± 0.000649309 (W 0.00132076) | 0.085977 ± 0.00107873 (W 0.00115318) |  |
| `dist_r2c_a2a/1x24x24/b1` | 0.067148 ± 0.00047499 (W 0.0029016) | 0.0683845 ± 0.000661024 (W 0.00292953) |  |
| `dist_r2c_p2p/1x24x24/b1` | 0.0677165 ± 0.000529282 (W 0.00146591) | 0.069852 ± 0.000336375 (W 0.00135312) |  |

## dist-len1, f32, 6T (CPU 16-21, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2r_a2a/1x24x24/b1` | 0.10955 ± 0.000460037 (W 0.00150804) | 0.112699 ± 0.000824925 (W 0.00196007) |  |
| `dist_c2r_p2p/1x24x24/b1` | 0.109032 ± 0.000583721 (W 0.0017123) | 0.112154 ± 0.000777056 (W 0.00203128) |  |
| `dist_r2c_a2a/1x24x24/b1` | 0.081779 ± 0.00116708 (W 0.00302818) | 0.0823365 ± 0.000728903 (W 0.00346658) |  |
| `dist_r2c_p2p/1x24x24/b1` | 0.0817705 ± 0.00054559 (W 0.00146132) | 0.083223 ± 0.00087135 (W 0.00193117) |  |

## dist-len1, f64, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2r_a2a/1x24x24/b1` | 0.0915755 ± 0.000322215 (W 0.000826537) | 0.143649 ± 0.000986676 (W 0.00174157) |  |
| `dist_c2r_p2p/1x24x24/b1` | 0.0962735 ± 0.000743792 (W 0.00175667) | 0.148263 ± 0.00116053 (W 0.00173854) |  |
| `dist_r2c_a2a/1x24x24/b1` | 0.079999 ± 0.000549334 (W 0.00142747) | 0.121706 ± 0.000382821 (W 0.00171319) |  |
| `dist_r2c_p2p/1x24x24/b1` | 0.0830825 ± 0.000484823 (W 0.00150991) | 0.125281 ± 0.000719038 (W 0.00161887) |  |

## dist-len1, f64, 4T (CPU 16-19, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2r_a2a/1x24x24/b1` | 0.0883755 ± 0.000563794 (W 0.00186491) | 0.11622 ± 0.00103426 (W 0.00200956) |  |
| `dist_c2r_p2p/1x24x24/b1` | 0.0878745 ± 0.000669552 (W 0.0020247) | 0.116267 ± 0.00111466 (W 0.00191973) |  |
| `dist_r2c_a2a/1x24x24/b1` | 0.070424 ± 0.000279945 (W 0.000580695) | 0.093438 ± 0.000640472 (W 0.00109586) |  |
| `dist_r2c_p2p/1x24x24/b1` | 0.070704 ± 0.000438398 (W 0.00096273) | 0.0936815 ± 0.000408404 (W 0.00145024) |  |

## dist-len1, f64, 6T (CPU 16-21, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2r_a2a/1x24x24/b1` | 0.11452 ± 0.000959497 (W 0.00239246) | 0.142848 ± 0.00134791 (W 0.00188884) |  |
| `dist_c2r_p2p/1x24x24/b1` | 0.112784 ± 0.00052106 (W 0.00187597) | 0.141619 ± 0.00118693 (W 0.00195216) |  |
| `dist_r2c_a2a/1x24x24/b1` | 0.084863 ± 0.000720893 (W 0.0015846) | 0.100966 ± 0.000542425 (W 0.00210791) |  |
| `dist_r2c_p2p/1x24x24/b1` | 0.085081 ± 0.000461857 (W 0.00116101) | 0.101585 ± 0.000648129 (W 0.00196305) |  |

## dist-rank9, f32, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_rank9_a2a/12x12x12/b2` | 0.0561725 ± 0.00107174 (W 0.00015086) | 0.09757 ± 0.000594574 (W 0.00136646) | `!` between-start range over 5% |
| `dist_c2c_rank9_inplace_a2a/12x12x12/b2` | 0.052739 ± 0.000115825 (W 0.000179273) | 0.094689 ± 0.000252644 (W 0.00162173) |  |
| `dist_c2c_rank9_inplace_p2p/12x12x12/b2` | 0.055206 ± 0.000232721 (W 0.000111662) | 0.09769 ± 0.000435505 (W 0.00155012) |  |
| `dist_c2c_rank9_p2p/12x12x12/b2` | 0.0579745 ± 0.00176115 (W 0.000130686) | 0.100117 ± 0.000614215 (W 0.0016136) | `!` between-start range over 5% |

## dist-rank9, f32, 4T (CPU 16-19, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_rank9_a2a/12x12x12/b2` | 0.058266 ± 0.000708739 (W 0.00252653) | 0.068749 ± 0.000982484 (W 0.00313173) |  |
| `dist_c2c_rank9_inplace_a2a/12x12x12/b2` | 0.0566535 ± 0.000420965 (W 0.000438603) | 0.0685665 ± 0.000875211 (W 0.0017439) |  |
| `dist_c2c_rank9_inplace_p2p/12x12x12/b2` | 0.05767 ± 0.000648705 (W 0.00184499) | 0.069334 ± 0.000990953 (W 0.000700118) |  |
| `dist_c2c_rank9_p2p/12x12x12/b2` | 0.058373 ± 0.00114444 (W 0.00109366) | 0.0701845 ± 0.00114412 (W 0.00113499) | `!` between-start range over 5% |

## dist-rank9, f32, 6T (CPU 16-21, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_rank9_a2a/12x12x12/b2` | 0.0760255 ± 0.000510898 (W 0.00347894) | 0.0839255 ± 0.00109567 (W 0.00357001) |  |
| `dist_c2c_rank9_inplace_a2a/12x12x12/b2` | 0.0745115 ± 0.000577553 (W 0.00099854) | 0.0829345 ± 0.000727695 (W 0.00103871) |  |
| `dist_c2c_rank9_inplace_p2p/12x12x12/b2` | 0.0750605 ± 0.000695486 (W 0.00185705) | 0.0834495 ± 0.000451318 (W 0.00188035) |  |
| `dist_c2c_rank9_p2p/12x12x12/b2` | 0.0758355 ± 0.000361184 (W 0.000951475) | 0.0837485 ± 0.000642495 (W 0.00140957) |  |

## dist-rank9, f64, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_rank9_a2a/12x12x12/b2` | 0.0768365 ± 0.000925324 (W 0.00125765) | 0.255346 ± 0.00223432 (W 0.00218525) |  |
| `dist_c2c_rank9_inplace_a2a/12x12x12/b2` | 0.0718585 ± 0.000934243 (W 0.00145896) | 0.256304 ± 0.00240175 (W 0.00191728) |  |
| `dist_c2c_rank9_inplace_p2p/12x12x12/b2` | 0.074177 ± 0.000471826 (W 0.000729245) | 0.258953 ± 0.00240778 (W 0.00217996) |  |
| `dist_c2c_rank9_p2p/12x12x12/b2` | 0.079702 ± 0.000760902 (W 0.000749589) | 0.258954 ± 0.00266694 (W 0.00198833) |  |

## dist-rank9, f64, 4T (CPU 16-19, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_rank9_a2a/12x12x12/b2` | 0.073729 ± 0.000765189 (W 0.00133308) | 0.119805 ± 0.00206665 (W 0.00231081) | `!` between-start range over 5% |
| `dist_c2c_rank9_inplace_a2a/12x12x12/b2` | 0.0736305 ± 0.00196293 (W 0.00117987) | 0.119041 ± 0.00566996 (W 0.00190892) | `!` between-start range over 5% |
| `dist_c2c_rank9_inplace_p2p/12x12x12/b2` | 0.074533 ± 0.000957889 (W 0.00189156) | 0.120098 ± 0.00515329 (W 0.0018082) | `!` between-start range over 5% |
| `dist_c2c_rank9_p2p/12x12x12/b2` | 0.074837 ± 0.000669103 (W 0.001106) | 0.120992 ± 0.00107397 (W 0.00201824) |  |

## dist-rank9, f64, 6T (CPU 16-21, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_rank9_a2a/12x12x12/b2` | 0.0853945 ± 0.000833071 (W 0.002219) | 0.116419 ± 0.00102522 (W 0.001764) |  |
| `dist_c2c_rank9_inplace_a2a/12x12x12/b2` | 0.0843285 ± 0.000716452 (W 0.00152252) | 0.115672 ± 0.00108759 (W 0.00188938) |  |
| `dist_c2c_rank9_inplace_p2p/12x12x12/b2` | 0.085298 ± 0.000547422 (W 0.0017053) | 0.115123 ± 0.000834202 (W 0.00165568) |  |
| `dist_c2c_rank9_p2p/12x12x12/b2` | 0.086027 ± 0.000801523 (W 0.00164237) | 0.117031 ± 0.00110936 (W 0.00188563) |  |

Repeated process sets describe observed repeatability under the recorded order schedule; they are not a paired baseline/candidate experiment and do not establish equal performance between engines.
