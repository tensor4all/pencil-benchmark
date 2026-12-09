# `pencil-local` on `xeon6226r-cpu`

- pencil-rs commit: `26c11b0275b19c76314bd4e845537907de28d997`
- features: `default`
- pencil-rs backend rows: `num-complex` 0.4.6 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index); `realfft` 3.5.0 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index); `rustfft` 6.4.1 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index)
- pencil-benchmark commit: `d82ec202b6f4eabb073280f630b11b4ab5bbe348`
- toolkit commit: `6f2135c9f706b75732a67ed9801458604cf7f6b3`
- measured binary SHA-256: `0d525b30bbd12fe5b369d706de37cc7f75adf18ef35e23cc3e9f28c6b809c868`
- hardware profile: `xeon6226r-cpu`
- host role: `development` — **provisional**: recorded on a development host, superseded by the measurement host's dataset
- timestamp: `2026-12-09T05:55:01.598797Z`
- timing policy: v2, median of 7 reps, priming 250 ms (time-based, identical on every row)
- guards: idle window 3 s, max busy 5.0% including SMT siblings, 3 attempts
- command: `scripts/record_run.py xeon6226r-cpu pencil-local`
- raw data: `data/results/xeon6226r-cpu/pencil-local/20261209T055213Z/`

## What was measured

- **Workload** — Deterministic smooth periodic/aperiodic real and complex fields in `f32` and `f64`. Each timed
iteration executes a forward + inverse pair (or forward + reverse permutation for
`local_transpose`) on pre-constructed plans and scratch buffers so caller data remains bounded
across repetitions and steady-state zero-allocation execution is exercised directly.
  Source: Synthesized deterministically inside `pbench` (`pbench/src/local.rs`) against the pinned
`pencil-rs` revision in `pins/pencil-rs.rev`.
  Known blind spot: `c2c_nd_inplace` (`LocalC2cNdPlan`) at `T0` has no native `fftw` constructor and is removed in `#234`, so the `fftw` row records `skipped` for that family.
  Known blind spot: `local_transpose` lives in `pencil-array` and is FFT-backend independent, so the `fftw` row records `skipped` to avoid duplicating an identical non-FFT loop.
- **Rows** — one row per engine in every table below:
  - `rustfft` — Default pure-Rust `RustFFT`/`RealFFT` backend in `pencil-fft` (and `pencil-array` for `local_transpose`).
    Identity: the measured `pencil-rs` revision in `library.commit`, pinned by `pins/pencil-rs.rev`
    As measured: `num-complex` 0.4.6 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index); `realfft` 3.5.0 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index); `rustfft` 6.4.1 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index)
  - `fftw` — Runtime-loaded native `FFTW3` (`libfftw3` + `libfftw3f`, `PlanningRigor::Estimate`, 1 thread) via `pencil-fftw`.
    Identity: the measured `pencil-rs` revision in `library.commit` plus the host's runtime `libfftw3`/`libfftw3f` shared libraries
    Caveat: Emits `skipped` when a family is backend-independent (`local_transpose`), lacks a `T0` native constructor (`c2c_nd_inplace`), or runs on a host without both `f32` and `f64` FFTW shared libraries.
    As measured: `num-complex` 0.4.6 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index); `realfft` 3.5.0 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index); `rustfft` 6.4.1 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index)

## Hardware

- CPU: `Intel(R) Xeon(R) Gold 6226R CPU @ 2.90GHz`
- logical CPUs: `32`
- L3: `44 MiB (2 instances)`
- L3 domains: `22 MiB shared per 16-core socket: 0-15, 16-31`
- OS / arch: `Linux 7.0.0-43-generic` / `x86_64`
- hostname: `shimanto`
- CPU sets: 1T -> `16`
- CPU allocation: read from Cpus_allowed_list of /proc/self/status, read inside the measured process (the harness's <csv>.affinity sidecar); **declared** = the wrapper pinned the process to the profile's list, **allocated** = the scheduler placed it and the list is its answer
  - 1T: **declared**, process allowed `16` (1 CPUs, per NUMA node 0/1, 12 cell(s) reported); matches the declaration
- CPU placement of this dataset: **(b) declared set** - the wrapper pinned each row to the profile's list; the site did not allocate it, and the set is a claim this harness enforced and read back.

Every timed cell matches a successful verification census, including operation variants.
Each cell is median of process medians ± sample SD of those medians; W is the median
within-process sample SD. All values are milliseconds. These are descriptive spreads,
not confidence intervals. The between-process spread includes the rotating-order schedule.
Each process retains 7 chronological calls; 2 complete process sets were declared and recorded.
Spread guide (computed from this run's own rows): per-engine between-start range median 0.66%, worst 6.93% among cells of 1 us or more (a sub-microsecond row is timer and scheduler jitter, not kernel time); 5 of 176 engine cells exceed 5% and carry `!`; median within-process relative SD 0.62%. A cell whose `±`, `W` or between-start range (the magnitude behind `!` and `p`) is as large as the difference you are reading is not evidence of a regression.
no row, so no ratio there is position-balanced). `!` marks a cell where some engine's own
per-start median range exceeds 5% of its median, and `p` a balanced cell whose estimated
position-effect ratio exceeds 1.05. Flagged cells are retained, not discarded; the
between-start variation can exceed the difference being compared.
`!` between-start range over 5%, `p` position effect over 5%, dispatch-dominated means the
row is under 20 us so 4T/8T pay thread-region start-up). Per-start ratios and every
chronological sample are in the run directory named at the top of this page (`run*.csv`).
These describe the recorded revisions; they are not a regression claim.

## local-1d, f32, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `c2c_1d/n256/b64` | 0.0372405 ± 0.000888833 (W 3.28259e-05) | 0.235685 ± 2.40416e-05 (W 0.00183363) |  |
| `c2c_1d/n63/b64` | 0.019578 ± 0.000504874 (W 4.14701e-05) | 0.0563455 ± 2.19203e-05 (W 2.69398e-05) | dispatch-dominated (row under 20 us) |
| `c2c_1d/n64/b64` | 0.007263 ± 1.41421e-05 (W 2.6819e-05) | 0.04268 ± 0.000115966 (W 0.000102796) | dispatch-dominated (row under 20 us) |
| `c2r_1d/n256/b64` | 0.048562 ± 4.80833e-05 (W 0.000648445) | 0.12264 ± 0.000204354 (W 0.00118892) |  |
| `c2r_1d/n63/b64` | 0.025452 ± 0.000155563 (W 5.19976e-05) | 0.0390405 ± 6.85894e-05 (W 0.00105412) |  |
| `c2r_1d/n64/b64` | 0.0140805 ± 0.000335876 (W 2.10735e-05) | 0.022476 ± 0.000763675 (W 0.000113724) | dispatch-dominated (row under 20 us) |
| `dht_1d/n256/b64` | 0.198054 ± 0.000643467 (W 0.00151894) | 0.161899 ± 0.000148492 (W 0.00145963) |  |
| `dht_1d/n63/b64` | 0.062407 ± 0.000709935 (W 0.000824824) | 0.0442415 ± 6.36396e-06 (W 5.18481e-05) |  |
| `dht_1d/n64/b64` | 0.049753 ± 0.000227688 (W 4.3393e-05) | 0.0353465 ± 5.58614e-05 (W 7.53328e-05) |  |
| `r2c_1d/n256/b64` | 0.049041 ± 9.75807e-05 (W 0.000837916) | 0.122374 ± 0.000148492 (W 0.00119178) |  |
| `r2c_1d/n63/b64` | 0.025468 ± 0.000250316 (W 0.000687772) | 0.0391175 ± 0.000147785 (W 0.000970975) |  |
| `r2c_1d/n64/b64` | 0.013838 ± 5.79828e-05 (W 2.37739e-05) | 0.022473 ± 0.000721249 (W 7.65134e-05) | dispatch-dominated (row under 20 us) |
| `r2r_dct1/n256/b64` | 0.401737 ± 0.00121693 (W 0.00210883) | 0.571628 ± 0.00104935 (W 0.0020462) |  |
| `r2r_dct1/n63/b64` | 0.142393 ± 0.00033234 (W 0.00160707) | 0.144998 ± 0.00391666 (W 0.00135795) |  |
| `r2r_dct1/n64/b64` | 0.0700325 ± 0.000818123 (W 0.00136612) | 0.08118 ± 0.00081883 (W 0.000975293) |  |
| `r2r_dct2/n256/b64` | 0.254159 ± 0.0021892 (W 0.00162318) | 0.184447 ± 0.000883883 (W 0.00103518) |  |
| `r2r_dct2/n63/b64` | 0.067744 ± 0.000499217 (W 3.88008e-05) | 0.0523375 ± 0.000727613 (W 0.000731059) |  |
| `r2r_dct2/n64/b64` | 0.0520725 ± 0.00113208 (W 0.000637419) | 0.043437 ± 0.000964494 (W 0.000638009) |  |
| `r2r_dct3/n256/b64` | 0.250727 ± 0.00161432 (W 0.00163914) | 0.184937 ± 0.00086267 (W 0.00119776) |  |
| `r2r_dct3/n63/b64` | 0.0663695 ± 0.00211778 (W 0.000735083) | 0.05256 ± 0.000875398 (W 5.52131e-05) |  |
| `r2r_dct3/n64/b64` | 0.051915 ± 0.000774989 (W 6.83718e-05) | 0.0434515 ± 0.0009751 (W 0.000110241) |  |
| `r2r_dct4/n256/b64` | 0.517777 ± 0.0105232 (W 0.00207855) | 0.163499 ± 0.000183141 (W 0.00189221) |  |
| `r2r_dct4/n63/b64` | 0.115719 ± 0.00131522 (W 0.0014927) | 0.0596835 ± 0.000914289 (W 0.000689907) |  |
| `r2r_dct4/n64/b64` | 0.0993625 ± 0.00353341 (W 0.00157216) | 0.037021 ± 0.00018809 (W 8.01448e-05) | `!` between-start range over 5% |
| `r2r_dst1/n256/b64` | 0.389748 ± 0.0066065 (W 0.00193725) | 2.74479 ± 0.00122612 (W 0.0014394) |  |
| `r2r_dst1/n63/b64` | 0.0353845 ± 0.000144957 (W 2.51634e-05) | 0.056404 ± 8.76812e-05 (W 0.000104394) |  |
| `r2r_dst1/n64/b64` | 0.089998 ± 0.000543058 (W 0.000874817) | 0.105291 ± 0.000917117 (W 0.000763081) |  |
| `r2r_dst2/n256/b64` | 0.272637 ± 0.00237941 (W 0.0020871) | 0.185333 ± 0.000860549 (W 0.00145651) |  |
| `r2r_dst2/n63/b64` | 0.0725035 ± 0.000171827 (W 0.00152784) | 0.0529835 ± 0.000849235 (W 0.000111651) |  |
| `r2r_dst2/n64/b64` | 0.0563445 ± 0.0017812 (W 0.00123675) | 0.043902 ± 0.000991364 (W 0.000612954) |  |
| `r2r_dst3/n256/b64` | 0.272921 ± 0.00268206 (W 0.00185212) | 0.185275 ± 0.000538108 (W 0.00256465) |  |
| `r2r_dst3/n63/b64` | 0.0716625 ± 0.00109814 (W 0.000957446) | 0.053021 ± 0.000692965 (W 0.00060885) |  |
| `r2r_dst3/n64/b64` | 0.056208 ± 0.00161503 (W 5.96712e-05) | 0.04413 ± 0.000859842 (W 0.000783654) |  |
| `r2r_dst4/n256/b64` | 0.502506 ± 0.00235962 (W 0.00207181) | 0.163166 ± 0.000160513 (W 0.00152388) |  |
| `r2r_dst4/n63/b64` | 0.116503 ± 0.00294722 (W 0.00123448) | 0.065338 ± 0.000636396 (W 0.000476119) |  |
| `r2r_dst4/n64/b64` | 0.100271 ± 0.00337502 (W 0.00130814) | 0.0365865 ± 0.000119501 (W 0.000461627) |  |

## local-1d, f64, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `c2c_1d/n256/b64` | 0.0695505 ± 0.00340896 (W 0.000120339) | 0.754421 ± 0.00137249 (W 0.00182576) | `!` between-start range over 5% |
| `c2c_1d/n63/b64` | 0.023363 ± 0.000321026 (W 2.3147e-05) | 0.18166 ± 0.00129896 (W 0.00161553) |  |
| `c2c_1d/n64/b64` | 0.0143275 ± 3.18198e-05 (W 0.000738822) | 0.163645 ± 0.00277822 (W 0.00127084) | dispatch-dominated (row under 20 us) |
| `c2r_1d/n256/b64` | 0.0635855 ± 0.000150614 (W 3.90804e-05) | 0.364141 ± 0.00249892 (W 0.00183227) |  |
| `c2r_1d/n63/b64` | 0.031899 ± 0.00122612 (W 0.000109547) | 0.111402 ± 0.000751655 (W 0.000870655) | `!` between-start range over 5% |
| `c2r_1d/n64/b64` | 0.0162095 ± 0.000150614 (W 2.42154e-05) | 0.0518385 ± 2.75772e-05 (W 0.000178477) | dispatch-dominated (row under 20 us) |
| `dht_1d/n256/b64` | 0.254968 ± 0.00181585 (W 0.00161608) | 0.573814 ± 0.00370736 (W 0.0018998) |  |
| `dht_1d/n63/b64` | 0.0718625 ± 6.71751e-05 (W 0.000819503) | 0.154877 ± 0.000640639 (W 0.00131965) |  |
| `dht_1d/n64/b64` | 0.06089 ± 7.07107e-06 (W 0.000661619) | 0.144331 ± 0.00013435 (W 0.00145957) |  |
| `r2c_1d/n256/b64` | 0.0622535 ± 0.000204354 (W 0.00143542) | 0.364903 ± 0.000289207 (W 0.00227555) |  |
| `r2c_1d/n63/b64` | 0.0318525 ± 0.000843578 (W 0.00109717) | 0.112069 ± 0.00160513 (W 0.00132406) |  |
| `r2c_1d/n64/b64` | 0.0162955 ± 7.14178e-05 (W 3.56627e-05) | 0.051957 ± 0.000148492 (W 7.99905e-05) | dispatch-dominated (row under 20 us) |
| `r2r_dct1/n256/b64` | 0.548219 ± 0.00213405 (W 0.0023557) | 2.48508 ± 0.00514562 (W 0.00215044) |  |
| `r2r_dct1/n63/b64` | 0.177701 ± 0.000806102 (W 0.00146577) | 0.560603 ± 0.000161927 (W 0.00262722) |  |
| `r2r_dct1/n64/b64` | 0.0643225 ± 0.0004179 (W 0.000773502) | 0.289049 ± 5.79828e-05 (W 0.00178546) |  |
| `r2r_dct2/n256/b64` | 0.456711 ± 0.00169281 (W 0.00178944) | 0.718787 ± 0.00132795 (W 0.00212461) |  |
| `r2r_dct2/n63/b64` | 0.104988 ± 0.00192969 (W 0.00137264) | 0.190337 ± 0.000367696 (W 0.00153923) |  |
| `r2r_dct2/n64/b64` | 0.0869685 ± 0.00187878 (W 0.000677621) | 0.180835 ± 0.000197283 (W 0.00171571) |  |
| `r2r_dct3/n256/b64` | 0.457612 ± 0.000794081 (W 0.00188954) | 0.717459 ± 0.00254841 (W 0.00185172) |  |
| `r2r_dct3/n63/b64` | 0.104445 ± 0.00255902 (W 0.00118305) | 0.190735 ± 0.000239709 (W 0.00173239) |  |
| `r2r_dct3/n64/b64` | 0.0868915 ± 0.00178262 (W 0.00151297) | 0.180523 ± 0.000203647 (W 0.00178159) |  |
| `r2r_dct4/n256/b64` | 1.04068 ± 0.0106299 (W 0.00125999) | 0.53371 ± 0.00144533 (W 0.00265735) |  |
| `r2r_dct4/n63/b64` | 0.24331 ± 0.000638517 (W 0.0023319) | 0.195124 ± 0.000752362 (W 0.00188349) |  |
| `r2r_dct4/n64/b64` | 0.171227 ± 0.0023978 (W 0.00146077) | 0.121054 ± 0.000108894 (W 0.00135527) |  |
| `r2r_dst1/n256/b64` | 0.693156 ± 0.005263 (W 0.00182357) | 5.24008 ± 0.000724784 (W 0.00217881) |  |
| `r2r_dst1/n63/b64` | 0.052641 ± 0.000766504 (W 3.03563e-05) | 0.17369 ± 0.00087752 (W 0.0015089) |  |
| `r2r_dst1/n64/b64` | 0.115984 ± 0.00101682 (W 0.00330736) | 0.434361 ± 0.000910754 (W 0.00187122) |  |
| `r2r_dst2/n256/b64` | 0.490896 ± 0.00132865 (W 0.00214909) | 0.719272 ± 0.00124663 (W 0.00203951) |  |
| `r2r_dst2/n63/b64` | 0.105512 ± 0.00498298 (W 0.00139213) | 0.190819 ± 0.000976514 (W 0.00156026) | `!` between-start range over 5% |
| `r2r_dst2/n64/b64` | 0.0889795 ± 0.00107975 (W 0.00143069) | 0.181754 ± 0.000441942 (W 0.00132124) |  |
| `r2r_dst3/n256/b64` | 0.489325 ± 0.00291328 (W 0.00234267) | 0.719838 ± 0.000726906 (W 0.00185983) |  |
| `r2r_dst3/n63/b64` | 0.105493 ± 0.00493561 (W 0.00127142) | 0.190911 ± 0.000248902 (W 0.0017635) | `!` between-start range over 5% |
| `r2r_dst3/n64/b64` | 0.088884 ± 0.000988535 (W 0.000855183) | 0.181637 ± 0.000527502 (W 0.00179083) |  |
| `r2r_dst4/n256/b64` | 1.04529 ± 0.00618365 (W 0.000873255) | 0.535037 ± 0.00405526 (W 0.00318158) |  |
| `r2r_dst4/n63/b64` | 0.244684 ± 0.000108187 (W 0.00190052) | 0.197763 ± 0.00137603 (W 0.00117373) |  |
| `r2r_dst4/n64/b64` | 0.172967 ± 0.00221819 (W 0.00147595) | 0.120534 ± 1.62635e-05 (W 0.0013733) |  |

## local-1d-len1, f32, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `c2c_1d/n1/b64` | 0.0004625 ± 7.07107e-07 (W 1.09823e-05) | 0.0019875 ± 7.07107e-07 (W 2.78716e-05) | dispatch-dominated (row under 20 us) |
| `c2r_1d/n1/b64` | 0.00357 ± 8.48528e-06 (W 4.33221e-05) | 0.0025425 ± 3.60624e-05 (W 4.35388e-05) | dispatch-dominated (row under 20 us) |
| `r2c_1d/n1/b64` | 0.003563 ± 4.80833e-05 (W 4.60159e-05) | 0.002571 ± 5.65685e-06 (W 2.19518e-05) | dispatch-dominated (row under 20 us) |
| `r2r_dct2/n1/b64` | 0.003162 ± 3.67696e-05 (W 1.31241e-05) | 0.0038525 ± 9.82878e-05 (W 3.95806e-05) | dispatch-dominated (row under 20 us) |
| `r2r_dst2/n1/b64` | 0.00332 ± 2.82843e-06 (W 1.23228e-05) | 0.003905 ± 1.27279e-05 (W 5.60607e-05) | dispatch-dominated (row under 20 us) |

## local-1d-len1, f64, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `c2c_1d/n1/b64` | 0.000516 ± 1.41421e-06 (W 1.18734e-05) | 0.0033295 ± 5.72756e-05 (W 2.23374e-05) | dispatch-dominated (row under 20 us) |
| `c2r_1d/n1/b64` | 0.003625 ± 5.65685e-06 (W 2.88152e-05) | 0.003361 ± 4.24264e-06 (W 2.00155e-05) | dispatch-dominated (row under 20 us) |
| `r2c_1d/n1/b64` | 0.003618 ± 0 (W 2.65279e-05) | 0.0033765 ± 7.77817e-06 (W 3.73282e-05) | dispatch-dominated (row under 20 us) |
| `r2r_dct2/n1/b64` | 0.0033525 ± 2.12132e-06 (W 1.9545e-05) | 0.004757 ± 2.54558e-05 (W 5.86228e-05) | dispatch-dominated (row under 20 us) |
| `r2r_dst2/n1/b64` | 0.003453 ± 1.41421e-06 (W 1.64821e-05) | 0.0071505 ± 3.04056e-05 (W 5.92548e-05) | dispatch-dominated (row under 20 us) |

## local-1d-len1-dht, f32, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dht_1d/n1/b4096` | 0.000962 ± 2.40416e-05 (W 1.97142e-05) | 0.001007 ± 2.96985e-05 (W 2.73092e-05) | dispatch-dominated (row under 20 us) |

## local-1d-len1-dht, f64, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dht_1d/n1/b4096` | 0.0020395 ± 7.00036e-05 (W 2.41532e-05) | 0.002036 ± 1.83848e-05 (W 2.34447e-05) | dispatch-dominated (row under 20 us) |

## local-3d, f32, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `c2c_nd_inplace/32x32x32/b1` | 0.796578 ± 0.0151858 (W 0.00217607) | - | `*` one row has no measurement here |
| `c2c_nd_inplace/64x64x64/b1` | 6.0357 ± 0.000455377 (W 0.00331909) | - | `*` one row has no measurement here |
| `local_transpose/32x32x32/b1` | 2.71373 ± 0.00139441 (W 0.00545373) | - | `*` one row has no measurement here |
| `local_transpose/64x64x64/b1` | 21.7292 ± 0.00780646 (W 0.0123554) | - | `*` one row has no measurement here |

## local-3d, f64, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `c2c_nd_inplace/32x32x32/b1` | 1.02711 ± 0.00365503 (W 0.00136327) | - | `*` one row has no measurement here |
| `c2c_nd_inplace/64x64x64/b1` | 8.85187 ± 0.0684246 (W 0.00587061) | - | `*` one row has no measurement here |
| `local_transpose/32x32x32/b1` | 2.72274 ± 0.00917471 (W 0.00518617) | - | `*` one row has no measurement here |
| `local_transpose/64x64x64/b1` | 21.8289 ± 0.00354614 (W 0.00866102) | - | `*` one row has no measurement here |

Not applicable to this population's shapes and reported as skipped: `c2c_nd_inplace/32`, `c2c_nd_inplace/64`, `local_transpose/32`, `local_transpose/64`.

Repeated process sets describe observed repeatability under the recorded order schedule; they are not a paired baseline/candidate experiment and do not establish equal performance between engines.
