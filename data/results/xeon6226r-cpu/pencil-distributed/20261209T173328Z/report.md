# `pencil-distributed` on `xeon6226r-cpu`

- pencil-rs commit: `26c11b0275b19c76314bd4e845537907de28d997`
- features: `default`
- pencil-rs backend rows: `num-complex` 0.4.6 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index); `realfft` 3.5.0 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index); `rustfft` 6.4.1 (linked dependency of the measured provider; source registry+https://github.com/rust-lang/crates.io-index)
- pencil-benchmark commit: `8be6f197ac4903ee14a9fd18b8ad8c397519f821`
- toolkit commit: `6f2135c9f706b75732a67ed9801458604cf7f6b3`
- measured binary SHA-256: `fed6a70153625c27c65e6f8045ca9df5202e5a3d4a05b4249c969b89be15dc8a`
- hardware profile: `xeon6226r-cpu`
- host role: `development` — **provisional**: recorded on a development host, superseded by the measurement host's dataset
- timestamp: `2026-12-09T18:08:00.085510Z`
- timing policy: v2, median of 7 reps, priming 250 ms (time-based, identical on every row)
- guards: idle window 3 s, max busy 5.0% including SMT siblings, 3 attempts
- command: `scripts/record_run.py xeon6226r-cpu pencil-distributed --no-publish --aa 8`
- raw data: `data/results/xeon6226r-cpu/pencil-distributed/20261209T173328Z/`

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
Spread guide (computed from this run's own rows): per-engine between-start range median 2.13%, worst 42.29% among cells of 1 us or more (a sub-microsecond row is timer and scheduler jitter, not kernel time); 72 of 624 engine cells exceed 5% and carry `!`; median within-process relative SD 0.32%. A cell whose `±`, `W` or between-start range (the magnitude behind `!` and `p`) is as large as the difference you are reading is not evidence of a regression.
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
| `dist_c2c_a2a/32x32x32/b1` | 0.547044 ± 0.00318631 (W 0.00263714) | 1.17977 ± 0.00387241 (W 0.00605808) |  |
| `dist_c2c_a2a/64x64x64/b1` | 6.72115 ± 0.102449 (W 0.00769986) | 14.699 ± 0.178725 (W 0.0085597) |  |
| `dist_c2c_inplace_a2a/32x32x32/b1` | 0.500069 ± 0.00249979 (W 0.00207599) | 1.14774 ± 0.00416606 (W 0.00420442) |  |
| `dist_c2c_inplace_a2a/64x64x64/b1` | 6.28496 ± 0.0735968 (W 0.00767943) | 14.9656 ± 0.260037 (W 0.00748485) |  |
| `dist_c2c_inplace_p2p/32x32x32/b1` | 0.504281 ± 0.00367625 (W 0.0023049) | 1.15197 ± 0.00618919 (W 0.00429837) |  |
| `dist_c2c_inplace_p2p/64x64x64/b1` | 6.27741 ± 0.077966 (W 0.00870523) | 14.9482 ± 0.265319 (W 0.0156094) |  |
| `dist_c2c_p2p/32x32x32/b1` | 0.55054 ± 0.00601386 (W 0.00278679) | 1.18892 ± 0.00232487 (W 0.00512146) |  |
| `dist_c2c_p2p/64x64x64/b1` | 6.68949 ± 0.0624072 (W 0.00985644) | 14.6918 ± 0.179713 (W 0.00762078) |  |
| `dist_c2r_a2a/32x32x32/b1` | 0.62851 ± 0.00468255 (W 0.00250437) | 0.889736 ± 0.00539472 (W 0.00698878) |  |
| `dist_c2r_a2a/64x64x64/b1` | 5.69695 ± 0.0447121 (W 0.0106594) | 9.21054 ± 0.102379 (W 0.0125743) |  |
| `dist_c2r_p2p/32x32x32/b1` | 0.634513 ± 0.0028901 (W 0.00244958) | 0.905919 ± 0.00486875 (W 0.00541684) |  |
| `dist_c2r_p2p/64x64x64/b1` | 5.72251 ± 0.0543426 (W 0.0170158) | 9.21064 ± 0.101244 (W 0.0124673) |  |
| `dist_dht_a2a/32x32x32/b1` | 1.52512 ± 0.00244577 (W 0.00208018) | 0.95025 ± 0.0053228 (W 0.00167723) |  |
| `dist_dht_a2a/64x64x64/b1` | 13.1287 ± 0.040872 (W 0.00520754) | 10.4029 ± 0.0278884 (W 0.00706889) |  |
| `dist_dht_inplace_a2a/32x32x32/b1` | 1.51607 ± 0.00144511 (W 0.00217639) | 0.938501 ± 0.00247111 (W 0.00168071) |  |
| `dist_dht_inplace_a2a/64x64x64/b1` | 13.0273 ± 0.115143 (W 0.00506754) | 10.2163 ± 0.052011 (W 0.00436718) |  |
| `dist_dht_inplace_p2p/32x32x32/b1` | 1.51874 ± 0.00155933 (W 0.00206304) | 0.941449 ± 0.00166567 (W 0.00134717) |  |
| `dist_dht_inplace_p2p/64x64x64/b1` | 13.0377 ± 0.115499 (W 0.0186008) | 10.2395 ± 0.0582391 (W 0.00414255) |  |
| `dist_dht_p2p/32x32x32/b1` | 1.52829 ± 0.0022109 (W 0.00198529) | 0.952754 ± 0.00247099 (W 0.00141728) |  |
| `dist_dht_p2p/64x64x64/b1` | 13.1345 ± 0.0410854 (W 0.00497532) | 10.4141 ± 0.0242396 (W 0.0054548) |  |
| `dist_mixed_c2c_r2r_a2a/32x32x32/b1` | 1.34478 ± 0.00389328 (W 0.00279149) | 1.61223 ± 0.00512074 (W 0.00557243) |  |
| `dist_mixed_c2c_r2r_a2a/64x64x64/b1` | 12.9789 ± 0.0273349 (W 0.00639017) | 18.6321 ± 0.153012 (W 0.00802365) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/32x32x32/b1` | 1.31024 ± 0.00981533 (W 0.0020931) | 1.57366 ± 0.00708869 (W 0.00545547) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/64x64x64/b1` | 12.5077 ± 0.0526052 (W 0.00828651) | 17.9768 ± 0.0833302 (W 0.00787777) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/32x32x32/b1` | 1.31455 ± 0.0109741 (W 0.0022715) | 1.584 ± 0.00707392 (W 0.00479916) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/64x64x64/b1` | 12.5269 ± 0.0513407 (W 0.00741833) | 17.9929 ± 0.0939466 (W 0.00768806) |  |
| `dist_mixed_c2c_r2r_p2p/32x32x32/b1` | 1.3546 ± 0.00407706 (W 0.00236738) | 1.61878 ± 0.00269261 (W 0.00502252) |  |
| `dist_mixed_c2c_r2r_p2p/64x64x64/b1` | 12.9897 ± 0.0433395 (W 0.00762482) | 18.5474 ± 0.107004 (W 0.00849327) |  |
| `dist_mixed_r2c_r2r_a2a/32x32x32/b1` | 0.655384 ± 0.00293865 (W 0.00203217) | 0.880599 ± 0.00351334 (W 0.0044639) |  |
| `dist_mixed_r2c_r2r_a2a/64x64x64/b1` | 5.38216 ± 0.0410041 (W 0.0148616) | 8.18042 ± 0.0735167 (W 0.00619308) |  |
| `dist_mixed_r2c_r2r_p2p/32x32x32/b1` | 0.661618 ± 0.00281115 (W 0.00202429) | 0.887706 ± 0.00579207 (W 0.00302958) |  |
| `dist_mixed_r2c_r2r_p2p/64x64x64/b1` | 5.42453 ± 0.0430732 (W 0.0122189) | 8.19649 ± 0.0402944 (W 0.00565334) |  |
| `dist_r2c_a2a/32x32x32/b1` | 0.463874 ± 0.0050985 (W 0.00219668) | 0.719508 ± 0.00558966 (W 0.00389899) |  |
| `dist_r2c_a2a/64x64x64/b1` | 3.97843 ± 0.0337005 (W 0.00892827) | 7.14796 ± 0.0521626 (W 0.00736393) |  |
| `dist_r2c_p2p/32x32x32/b1` | 0.465084 ± 0.00392643 (W 0.00260163) | 0.722932 ± 0.00511257 (W 0.00360539) |  |
| `dist_r2c_p2p/64x64x64/b1` | 3.98606 ± 0.0294476 (W 0.00488772) | 7.14774 ± 0.0519222 (W 0.0058703) |  |
| `dist_r2r_dct2_a2a/32x32x32/b1` | 1.61855 ± 0.0189959 (W 0.00212314) | 1.21973 ± 0.0023634 (W 0.00291584) |  |
| `dist_r2r_dct2_a2a/64x64x64/b1` | 13.508 ± 0.247807 (W 0.00936847) | 11.8018 ± 0.0335107 (W 0.00918664) | `!` between-start range over 5% |
| `dist_r2r_dct2_p2p/32x32x32/b1` | 1.58246 ± 0.0186922 (W 0.00230966) | 1.22598 ± 0.00323544 (W 0.00298705) |  |
| `dist_r2r_dct2_p2p/64x64x64/b1` | 13.5987 ± 0.0865621 (W 0.00704371) | 11.825 ± 0.0217623 (W 0.00628822) |  |
| `dist_r2r_inplace_a2a/32x32x32/b1` | 1.60431 ± 0.00831783 (W 0.00186236) | 1.20991 ± 0.00178139 (W 0.00301448) |  |
| `dist_r2r_inplace_a2a/64x64x64/b1` | 13.22 ± 0.155143 (W 0.00633094) | 11.64 ± 0.0506961 (W 0.00858294) |  |
| `dist_r2r_inplace_p2p/32x32x32/b1` | 1.57046 ± 0.0118772 (W 0.00204709) | 1.21295 ± 0.00156784 (W 0.00226664) |  |
| `dist_r2r_inplace_p2p/64x64x64/b1` | 13.1511 ± 0.147915 (W 0.00673873) | 11.6721 ± 0.0490114 (W 0.00734985) |  |

## dist-3d, f32, 4T (CPU 16-19, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_a2a/32x32x32/b1` | 0.206267 ± 0.0023964 (W 0.00452435) | 0.369975 ± 0.00403276 (W 0.00554922) |  |
| `dist_c2c_a2a/64x64x64/b1` | 1.44045 ± 0.00778934 (W 0.003168) | 3.49831 ± 0.00767956 (W 0.00607018) |  |
| `dist_c2c_inplace_a2a/32x32x32/b1` | 0.199197 ± 0.00191749 (W 0.00152781) | 0.363233 ± 0.00111073 (W 0.00249555) |  |
| `dist_c2c_inplace_a2a/64x64x64/b1` | 1.35741 ± 0.0169846 (W 0.00307726) | 3.59395 ± 0.00781816 (W 0.0125296) |  |
| `dist_c2c_inplace_p2p/32x32x32/b1` | 0.198235 ± 0.00110885 (W 0.00209357) | 0.363973 ± 0.00478847 (W 0.0032226) |  |
| `dist_c2c_inplace_p2p/64x64x64/b1` | 1.3595 ± 0.0156025 (W 0.00308722) | 3.59598 ± 0.00732198 (W 0.0061006) |  |
| `dist_c2c_p2p/32x32x32/b1` | 0.207519 ± 0.00142679 (W 0.00190112) | 0.369156 ± 0.000845038 (W 0.00254932) |  |
| `dist_c2c_p2p/64x64x64/b1` | 1.43817 ± 0.00634652 (W 0.00352937) | 3.50471 ± 0.00897408 (W 0.00684362) |  |
| `dist_c2r_a2a/32x32x32/b1` | 0.233244 ± 0.00170881 (W 0.00179362) | 0.301037 ± 0.00121424 (W 0.00220914) |  |
| `dist_c2r_a2a/64x64x64/b1` | 1.44022 ± 0.0108812 (W 0.00305674) | 2.34514 ± 0.00591818 (W 0.00363843) |  |
| `dist_c2r_p2p/32x32x32/b1` | 0.233931 ± 0.00129777 (W 0.00203266) | 0.303116 ± 0.000954881 (W 0.0019265) |  |
| `dist_c2r_p2p/64x64x64/b1` | 1.43605 ± 0.0067599 (W 0.00347315) | 2.34669 ± 0.00599064 (W 0.00433889) |  |
| `dist_dht_a2a/32x32x32/b1` | 0.431592 ± 0.00135115 (W 0.00252015) | 0.28805 ± 0.00159602 (W 0.00209401) |  |
| `dist_dht_a2a/64x64x64/b1` | 3.23808 ± 0.0199035 (W 0.00318687) | 2.53788 ± 0.0112308 (W 0.0038515) |  |
| `dist_dht_inplace_a2a/32x32x32/b1` | 0.428492 ± 0.00530763 (W 0.00244154) | 0.286179 ± 0.000864581 (W 0.0018424) |  |
| `dist_dht_inplace_a2a/64x64x64/b1` | 3.20303 ± 0.00764257 (W 0.00287051) | 2.49377 ± 0.0046751 (W 0.00273613) |  |
| `dist_dht_inplace_p2p/32x32x32/b1` | 0.428145 ± 0.00235729 (W 0.00220389) | 0.286728 ± 0.00195538 (W 0.00212112) |  |
| `dist_dht_inplace_p2p/64x64x64/b1` | 3.20392 ± 0.0071928 (W 0.00304901) | 2.49195 ± 0.00610198 (W 0.00332776) |  |
| `dist_dht_p2p/32x32x32/b1` | 0.431763 ± 0.00224065 (W 0.00259556) | 0.288849 ± 0.0013989 (W 0.00199958) |  |
| `dist_dht_p2p/64x64x64/b1` | 3.23971 ± 0.018868 (W 0.00331893) | 2.5361 ± 0.00775575 (W 0.00312361) |  |
| `dist_mixed_c2c_r2r_a2a/32x32x32/b1` | 0.421281 ± 0.00163873 (W 0.00238511) | 0.493999 ± 0.0050285 (W 0.00273602) |  |
| `dist_mixed_c2c_r2r_a2a/64x64x64/b1` | 3.10712 ± 0.00949532 (W 0.00656028) | 4.53082 ± 0.0307081 (W 0.0120243) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/32x32x32/b1` | 0.410389 ± 0.00156341 (W 0.00232325) | 0.485103 ± 0.00371768 (W 0.00256461) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/64x64x64/b1` | 3.02526 ± 0.0162454 (W 0.00814464) | 4.42169 ± 0.0230978 (W 0.0116092) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/32x32x32/b1` | 0.411631 ± 0.00132678 (W 0.00237406) | 0.483646 ± 0.00485991 (W 0.00260952) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/64x64x64/b1` | 3.03536 ± 0.0257012 (W 0.00717548) | 4.43471 ± 0.0277283 (W 0.0110702) |  |
| `dist_mixed_c2c_r2r_p2p/32x32x32/b1` | 0.420079 ± 0.0018192 (W 0.00198528) | 0.495804 ± 0.00524847 (W 0.00250423) |  |
| `dist_mixed_c2c_r2r_p2p/64x64x64/b1` | 3.11491 ± 0.00796648 (W 0.00848647) | 4.52806 ± 0.0307149 (W 0.0115531) |  |
| `dist_mixed_r2c_r2r_a2a/32x32x32/b1` | 0.24467 ± 0.001709 (W 0.001927) | 0.306593 ± 0.00215484 (W 0.00254175) |  |
| `dist_mixed_r2c_r2r_a2a/64x64x64/b1` | 1.38685 ± 0.0114369 (W 0.00289455) | 2.10502 ± 0.0067372 (W 0.00348586) |  |
| `dist_mixed_r2c_r2r_p2p/32x32x32/b1` | 0.246275 ± 0.00325379 (W 0.00206403) | 0.307281 ± 0.00131759 (W 0.00222088) |  |
| `dist_mixed_r2c_r2r_p2p/64x64x64/b1` | 1.39023 ± 0.0124325 (W 0.00321566) | 2.10517 ± 0.00673055 (W 0.00429822) |  |
| `dist_r2c_a2a/32x32x32/b1` | 0.183263 ± 0.001181 (W 0.00168045) | 0.251812 ± 0.00873131 (W 0.00210944) | `!` between-start range over 5% |
| `dist_r2c_a2a/64x64x64/b1` | 0.994806 ± 0.00551858 (W 0.00256595) | 1.81498 ± 0.00410124 (W 0.00399246) |  |
| `dist_r2c_p2p/32x32x32/b1` | 0.184573 ± 0.00245198 (W 0.00179787) | 0.25224 ± 0.00210562 (W 0.00194582) |  |
| `dist_r2c_p2p/64x64x64/b1` | 0.991906 ± 0.00605528 (W 0.00247907) | 1.81134 ± 0.00496409 (W 0.00391922) |  |
| `dist_r2r_dct2_a2a/32x32x32/b1` | 0.444062 ± 0.00548001 (W 0.00195249) | 0.356617 ± 0.00142665 (W 0.00213345) |  |
| `dist_r2r_dct2_a2a/64x64x64/b1` | 3.43832 ± 0.0292622 (W 0.00488159) | 2.8995 ± 0.00666953 (W 0.00929369) |  |
| `dist_r2r_dct2_p2p/32x32x32/b1` | 0.438971 ± 0.00623694 (W 0.00234849) | 0.357684 ± 0.00080266 (W 0.00201594) |  |
| `dist_r2r_dct2_p2p/64x64x64/b1` | 3.3835 ± 0.0293334 (W 0.00604702) | 2.91002 ± 0.0190965 (W 0.00894661) |  |
| `dist_r2r_inplace_a2a/32x32x32/b1` | 0.437542 ± 0.00345303 (W 0.00212374) | 0.354336 ± 0.000959564 (W 0.00237273) |  |
| `dist_r2r_inplace_a2a/64x64x64/b1` | 3.33898 ± 0.0518983 (W 0.00582247) | 2.84789 ± 0.0167426 (W 0.005943) |  |
| `dist_r2r_inplace_p2p/32x32x32/b1` | 0.430439 ± 0.00462392 (W 0.00203205) | 0.354886 ± 0.000721447 (W 0.00234763) |  |
| `dist_r2r_inplace_p2p/64x64x64/b1` | 3.37921 ± 0.0651612 (W 0.00717545) | 2.84524 ± 0.00683242 (W 0.00331995) | `!` between-start range over 5% |

## dist-3d, f32, 6T (CPU 16-21, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_a2a/32x32x32/b1` | 0.183805 ± 0.00211221 (W 0.00452071) | 0.296945 ± 0.00259062 (W 0.00520216) |  |
| `dist_c2c_a2a/64x64x64/b1` | 1.06828 ± 0.00883894 (W 0.00219247) | 2.45726 ± 0.0163696 (W 0.00400524) |  |
| `dist_c2c_inplace_a2a/32x32x32/b1` | 0.182086 ± 0.00268458 (W 0.00255589) | 0.292111 ± 0.00439349 (W 0.0024166) |  |
| `dist_c2c_inplace_a2a/64x64x64/b1` | 1.00827 ± 0.00960419 (W 0.00157903) | 2.51738 ± 0.00415827 (W 0.00391818) |  |
| `dist_c2c_inplace_p2p/32x32x32/b1` | 0.177631 ± 0.00277427 (W 0.00225462) | 0.290316 ± 0.000832764 (W 0.00206088) |  |
| `dist_c2c_inplace_p2p/64x64x64/b1` | 0.981473 ± 0.00952934 (W 0.00170429) | 2.49113 ± 0.00770426 (W 0.00363442) |  |
| `dist_c2c_p2p/32x32x32/b1` | 0.184258 ± 0.00194665 (W 0.00223136) | 0.295325 ± 0.00279079 (W 0.00320489) |  |
| `dist_c2c_p2p/64x64x64/b1` | 1.0391 ± 0.0130442 (W 0.00147289) | 2.4334 ± 0.0271503 (W 0.004456) |  |
| `dist_c2r_a2a/32x32x32/b1` | 0.226998 ± 0.00343009 (W 0.00311758) | 0.274474 ± 0.00740682 (W 0.00348105) | `!` between-start range over 5% |
| `dist_c2r_a2a/64x64x64/b1` | 1.06066 ± 0.00270725 (W 0.00425755) | 1.65437 ± 0.00806572 (W 0.00795681) |  |
| `dist_c2r_p2p/32x32x32/b1` | 0.228083 ± 0.00395359 (W 0.0022812) | 0.275382 ± 0.00302091 (W 0.00247189) | `!` between-start range over 5% |
| `dist_c2r_p2p/64x64x64/b1` | 1.03944 ± 0.00354398 (W 0.00268149) | 1.64391 ± 0.0170611 (W 0.00535594) |  |
| `dist_dht_a2a/32x32x32/b1` | 0.342239 ± 0.00228705 (W 0.00337149) | 0.243115 ± 0.0015806 (W 0.00213278) |  |
| `dist_dht_a2a/64x64x64/b1` | 2.22708 ± 0.00576721 (W 0.00516348) | 1.75672 ± 0.0439542 (W 0.00451602) | `!` between-start range over 5% |
| `dist_dht_inplace_a2a/32x32x32/b1` | 0.340552 ± 0.00185314 (W 0.00295243) | 0.241551 ± 0.00105135 (W 0.00299894) |  |
| `dist_dht_inplace_a2a/64x64x64/b1` | 2.20172 ± 0.00856871 (W 0.00472878) | 1.73214 ± 0.00737509 (W 0.00372715) |  |
| `dist_dht_inplace_p2p/32x32x32/b1` | 0.339487 ± 0.00114634 (W 0.00194657) | 0.241607 ± 0.00170977 (W 0.00190723) |  |
| `dist_dht_inplace_p2p/64x64x64/b1` | 2.18963 ± 0.00718383 (W 0.00243882) | 1.72619 ± 0.061281 (W 0.00331731) | `!` between-start range over 5% |
| `dist_dht_p2p/32x32x32/b1` | 0.342704 ± 0.00140329 (W 0.00194397) | 0.243969 ± 0.00167743 (W 0.00216746) |  |
| `dist_dht_p2p/64x64x64/b1` | 2.21569 ± 0.00434076 (W 0.00388781) | 1.74904 ± 0.0209217 (W 0.00432736) |  |
| `dist_mixed_c2c_r2r_a2a/32x32x32/b1` | 0.344809 ± 0.00163582 (W 0.00353548) | 0.396439 ± 0.00873567 (W 0.00346458) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_a2a/64x64x64/b1` | 2.19435 ± 0.0101051 (W 0.00375637) | 3.16442 ± 0.0231252 (W 0.00803895) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/32x32x32/b1` | 0.337805 ± 0.00230931 (W 0.00316997) | 0.391381 ± 0.00987955 (W 0.00382648) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_a2a/64x64x64/b1` | 2.12137 ± 0.0230839 (W 0.00384686) | 3.09159 ± 0.0397893 (W 0.00969709) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/32x32x32/b1` | 0.335788 ± 0.00248216 (W 0.00200846) | 0.386564 ± 0.00769703 (W 0.00273215) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_p2p/64x64x64/b1` | 2.09737 ± 0.0226986 (W 0.00325839) | 3.05129 ± 0.0691288 (W 0.003311) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_p2p/32x32x32/b1` | 0.343921 ± 0.00500848 (W 0.0023386) | 0.395058 ± 0.0098336 (W 0.00223124) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_p2p/64x64x64/b1` | 2.16256 ± 0.00638521 (W 0.003715) | 3.11084 ± 0.037546 (W 0.00311072) |  |
| `dist_mixed_r2c_r2r_a2a/32x32x32/b1` | 0.225865 ± 0.00223115 (W 0.00308703) | 0.270832 ± 0.00323922 (W 0.00276451) |  |
| `dist_mixed_r2c_r2r_a2a/64x64x64/b1` | 1.02496 ± 0.00604631 (W 0.00395582) | 1.517 ± 0.0135371 (W 0.00532276) |  |
| `dist_mixed_r2c_r2r_p2p/32x32x32/b1` | 0.226726 ± 0.00148202 (W 0.00207922) | 0.268802 ± 0.00260967 (W 0.00225604) |  |
| `dist_mixed_r2c_r2r_p2p/64x64x64/b1` | 1.0069 ± 0.00829502 (W 0.00162766) | 1.4995 ± 0.0237468 (W 0.003334) |  |
| `dist_r2c_a2a/32x32x32/b1` | 0.173019 ± 0.00270456 (W 0.00252635) | 0.218585 ± 0.00112923 (W 0.00179339) |  |
| `dist_r2c_a2a/64x64x64/b1` | 0.736441 ± 0.00752136 (W 0.00501414) | 1.30707 ± 0.00665592 (W 0.00650986) |  |
| `dist_r2c_p2p/32x32x32/b1` | 0.172374 ± 0.00301566 (W 0.00243374) | 0.219006 ± 0.0039389 (W 0.00214209) |  |
| `dist_r2c_p2p/64x64x64/b1` | 0.724674 ± 0.0062145 (W 0.00333408) | 1.28864 ± 0.00230126 (W 0.00442721) |  |
| `dist_r2r_dct2_a2a/32x32x32/b1` | 0.347884 ± 0.00197721 (W 0.00259489) | 0.290282 ± 0.0106663 (W 0.00283388) | `!` between-start range over 5% |
| `dist_r2r_dct2_a2a/64x64x64/b1` | 2.32315 ± 0.0326118 (W 0.00565958) | 2.01478 ± 0.0367531 (W 0.00478547) | `!` between-start range over 5% |
| `dist_r2r_dct2_p2p/32x32x32/b1` | 0.343199 ± 0.00289116 (W 0.00217882) | 0.290427 ± 0.0117949 (W 0.00254776) | `!` between-start range over 5% |
| `dist_r2r_dct2_p2p/64x64x64/b1` | 2.30066 ± 0.0249634 (W 0.00365597) | 2.00054 ± 0.0544414 (W 0.00453815) | `!` between-start range over 5% |
| `dist_r2r_inplace_a2a/32x32x32/b1` | 0.34638 ± 0.00141585 (W 0.00284303) | 0.288493 ± 0.013207 (W 0.00263936) | `!` between-start range over 5% |
| `dist_r2r_inplace_a2a/64x64x64/b1` | 2.31483 ± 0.0505183 (W 0.00493291) | 1.98409 ± 0.0561686 (W 0.00444598) | `!` between-start range over 5% |
| `dist_r2r_inplace_p2p/32x32x32/b1` | 0.341042 ± 0.00447305 (W 0.00223365) | 0.28891 ± 0.0124485 (W 0.00212616) | `!` between-start range over 5% |
| `dist_r2r_inplace_p2p/64x64x64/b1` | 2.26082 ± 0.051405 (W 0.0024143) | 1.97911 ± 0.0362046 (W 0.00319265) | `!` between-start range over 5% |

## dist-3d, f64, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_a2a/32x32x32/b1` | 0.873094 ± 0.0116792 (W 0.00266891) | 2.79451 ± 0.0140465 (W 0.00330411) |  |
| `dist_c2c_a2a/64x64x64/b1` | 11.7214 ± 0.101576 (W 0.0215704) | 46.7738 ± 0.111894 (W 0.0571151) |  |
| `dist_c2c_inplace_a2a/32x32x32/b1` | 0.812945 ± 0.0347014 (W 0.00266913) | 2.74648 ± 0.0178717 (W 0.00304208) | `!` between-start range over 5% |
| `dist_c2c_inplace_a2a/64x64x64/b1` | 10.2876 ± 0.0471487 (W 0.0137087) | 48.6877 ± 0.0912375 (W 0.0242006) |  |
| `dist_c2c_inplace_p2p/32x32x32/b1` | 0.824129 ± 0.0349948 (W 0.00239795) | 2.75804 ± 0.0167824 (W 0.00272346) | `!` between-start range over 5% |
| `dist_c2c_inplace_p2p/64x64x64/b1` | 10.3056 ± 0.0527871 (W 0.014476) | 48.7582 ± 0.201835 (W 0.016904) |  |
| `dist_c2c_p2p/32x32x32/b1` | 0.884138 ± 0.013114 (W 0.00266912) | 2.81106 ± 0.00813697 (W 0.00323921) |  |
| `dist_c2c_p2p/64x64x64/b1` | 11.7759 ± 0.109227 (W 0.0232583) | 46.783 ± 0.0727584 (W 0.0376091) |  |
| `dist_c2r_a2a/32x32x32/b1` | 0.750061 ± 0.00596246 (W 0.00299121) | 1.70466 ± 0.00748834 (W 0.00627456) |  |
| `dist_c2r_a2a/64x64x64/b1` | 8.37592 ± 0.0337921 (W 0.011265) | 23.8431 ± 0.0546759 (W 0.0122385) |  |
| `dist_c2r_p2p/32x32x32/b1` | 0.763012 ± 0.0050503 (W 0.00293114) | 1.70725 ± 0.00767598 (W 0.00350476) |  |
| `dist_c2r_p2p/64x64x64/b1` | 8.40524 ± 0.220378 (W 0.011573) | 23.8484 ± 0.053406 (W 0.0113457) | `!` between-start range over 5% |
| `dist_dht_a2a/32x32x32/b1` | 1.80472 ± 0.0123733 (W 0.00248041) | 2.16818 ± 0.0177719 (W 0.00280939) |  |
| `dist_dht_a2a/64x64x64/b1` | 17.3245 ± 0.0191106 (W 0.0126085) | 33.0498 ± 0.489686 (W 0.0134948) |  |
| `dist_dht_inplace_a2a/32x32x32/b1` | 1.76973 ± 0.0490165 (W 0.00338676) | 2.12319 ± 0.0160562 (W 0.0031084) | `!` between-start range over 5% |
| `dist_dht_inplace_a2a/64x64x64/b1` | 16.7932 ± 0.16906 (W 0.00598084) | 32.6607 ± 0.273778 (W 0.0193162) |  |
| `dist_dht_inplace_p2p/32x32x32/b1` | 1.77481 ± 0.0471898 (W 0.00272879) | 2.12925 ± 0.017948 (W 0.00277269) | `!` between-start range over 5% |
| `dist_dht_inplace_p2p/64x64x64/b1` | 16.8157 ± 0.147869 (W 0.00684645) | 32.6332 ± 0.195996 (W 0.017351) |  |
| `dist_dht_p2p/32x32x32/b1` | 1.81218 ± 0.0128554 (W 0.0023379) | 2.1778 ± 0.0178018 (W 0.00269617) |  |
| `dist_dht_p2p/64x64x64/b1` | 17.153 ± 0.165822 (W 0.00556776) | 33.0178 ± 0.146096 (W 0.0142694) |  |
| `dist_mixed_c2c_r2r_a2a/32x32x32/b1` | 1.81224 ± 0.0113042 (W 0.00300481) | 4.28838 ± 0.0238264 (W 0.00352175) |  |
| `dist_mixed_c2c_r2r_a2a/64x64x64/b1` | 19.6025 ± 0.616934 (W 0.0265703) | 64.838 ± 0.860832 (W 0.0793027) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_a2a/32x32x32/b1` | 1.72931 ± 0.0265762 (W 0.00304723) | 4.20912 ± 0.337557 (W 0.00311049) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_a2a/64x64x64/b1` | 17.9446 ± 0.802701 (W 0.0367626) | 62.8602 ± 1.77103 (W 0.0467902) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_p2p/32x32x32/b1` | 1.74196 ± 0.0270003 (W 0.00276995) | 4.21107 ± 0.338353 (W 0.0069462) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_p2p/64x64x64/b1` | 17.9054 ± 0.0861575 (W 0.0134613) | 62.8621 ± 1.25524 (W 0.0268867) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_p2p/32x32x32/b1` | 1.82317 ± 0.00977478 (W 0.00244942) | 4.31324 ± 0.0569793 (W 0.00447597) |  |
| `dist_mixed_c2c_r2r_p2p/64x64x64/b1` | 19.6257 ± 0.218941 (W 0.0253432) | 64.8531 ± 2.2184 (W 0.0407442) | `!` between-start range over 5% |
| `dist_mixed_r2c_r2r_a2a/32x32x32/b1` | 0.828865 ± 0.00383961 (W 0.00232282) | 2.0369 ± 0.0076351 (W 0.00219297) |  |
| `dist_mixed_r2c_r2r_a2a/64x64x64/b1` | 8.31973 ± 0.0286747 (W 0.0119759) | 24.733 ± 0.322999 (W 0.00927405) |  |
| `dist_mixed_r2c_r2r_p2p/32x32x32/b1` | 0.83529 ± 0.00330473 (W 0.00178711) | 2.05249 ± 0.00741288 (W 0.0022632) |  |
| `dist_mixed_r2c_r2r_p2p/64x64x64/b1` | 8.345 ± 0.0230242 (W 0.0164039) | 24.7633 ± 0.336635 (W 0.0162555) |  |
| `dist_r2c_a2a/32x32x32/b1` | 0.5537 ± 0.00394671 (W 0.00276263) | 1.48894 ± 0.00725404 (W 0.00303938) |  |
| `dist_r2c_a2a/64x64x64/b1` | 6.14218 ± 0.0531911 (W 0.0120775) | 19.8486 ± 0.0152066 (W 0.0120147) |  |
| `dist_r2c_p2p/32x32x32/b1` | 0.561953 ± 0.00467417 (W 0.0032686) | 1.49854 ± 0.00732889 (W 0.00282994) |  |
| `dist_r2c_p2p/64x64x64/b1` | 6.16112 ± 0.0552987 (W 0.0129156) | 19.8984 ± 0.0761522 (W 0.0166267) |  |
| `dist_r2r_dct2_a2a/32x32x32/b1` | 2.35204 ± 0.0265543 (W 0.0030257) | 3.06794 ± 0.0223971 (W 0.00232379) |  |
| `dist_r2r_dct2_a2a/64x64x64/b1` | 22.1588 ± 0.46608 (W 0.0139124) | 40.0993 ± 0.701191 (W 0.0118643) | `!` between-start range over 5% |
| `dist_r2r_dct2_p2p/32x32x32/b1` | 2.33499 ± 0.0323161 (W 0.00319098) | 3.09366 ± 0.0289173 (W 0.0017167) |  |
| `dist_r2r_dct2_p2p/64x64x64/b1` | 22.1669 ± 0.222644 (W 0.0101547) | 40.1257 ± 0.111595 (W 0.0169962) |  |
| `dist_r2r_inplace_a2a/32x32x32/b1` | 2.29421 ± 0.0118075 (W 0.00219055) | 3.02282 ± 0.0169941 (W 0.00175276) |  |
| `dist_r2r_inplace_a2a/64x64x64/b1` | 21.4783 ± 0.140822 (W 0.00708937) | 39.6542 ± 0.0987713 (W 0.00996936) |  |
| `dist_r2r_inplace_p2p/32x32x32/b1` | 2.28768 ± 0.0118178 (W 0.00232833) | 3.0213 ± 0.00966027 (W 0.00165041) |  |
| `dist_r2r_inplace_p2p/64x64x64/b1` | 21.4879 ± 0.143291 (W 0.00809532) | 39.6432 ± 0.0921116 (W 0.00751694) |  |

## dist-3d, f64, 4T (CPU 16-19, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_a2a/32x32x32/b1` | 0.267778 ± 0.00320652 (W 0.00289081) | 0.75218 ± 0.00182346 (W 0.00279133) |  |
| `dist_c2c_a2a/64x64x64/b1` | 2.84976 ± 0.0112538 (W 0.0104911) | 11.6809 ± 0.0269164 (W 0.0126295) |  |
| `dist_c2c_inplace_a2a/32x32x32/b1` | 0.253202 ± 0.0056562 (W 0.0022553) | 0.739019 ± 0.00226063 (W 0.0021045) | `!` between-start range over 5% |
| `dist_c2c_inplace_a2a/64x64x64/b1` | 2.4386 ± 0.026315 (W 0.00436552) | 12.1602 ± 0.0168744 (W 0.0103395) |  |
| `dist_c2c_inplace_p2p/32x32x32/b1` | 0.254216 ± 0.00603581 (W 0.00229164) | 0.739434 ± 0.00378827 (W 0.00224114) | `!` between-start range over 5% |
| `dist_c2c_inplace_p2p/64x64x64/b1` | 2.43676 ± 0.0242347 (W 0.0051274) | 12.1553 ± 0.0225892 (W 0.0081574) |  |
| `dist_c2c_p2p/32x32x32/b1` | 0.269528 ± 0.00290894 (W 0.00290919) | 0.753854 ± 0.00173637 (W 0.00290133) |  |
| `dist_c2c_p2p/64x64x64/b1` | 2.84512 ± 0.0197376 (W 0.0134291) | 11.7006 ± 0.0286092 (W 0.0140653) |  |
| `dist_c2r_a2a/32x32x32/b1` | 0.281487 ± 0.00583532 (W 0.00440275) | 0.529285 ± 0.0040657 (W 0.00312501) | `!` between-start range over 5% |
| `dist_c2r_a2a/64x64x64/b1` | 2.01314 ± 0.0109947 (W 0.00293018) | 6.0714 ± 0.0171687 (W 0.00603481) |  |
| `dist_c2r_p2p/32x32x32/b1` | 0.281612 ± 0.00489166 (W 0.00258027) | 0.530071 ± 0.0034223 (W 0.00299826) | `!` between-start range over 5% |
| `dist_c2r_p2p/64x64x64/b1` | 2.01393 ± 0.010576 (W 0.00269643) | 6.07128 ± 0.0100737 (W 0.00617236) |  |
| `dist_dht_a2a/32x32x32/b1` | 0.525374 ± 0.00436967 (W 0.00264094) | 0.613523 ± 0.0586802 (W 0.00230772) | `!` between-start range over 5% |
| `dist_dht_a2a/64x64x64/b1` | 4.16255 ± 0.0242861 (W 0.00910104) | 8.232 ± 0.198645 (W 0.0063149) | `!` between-start range over 5% |
| `dist_dht_inplace_a2a/32x32x32/b1` | 0.517247 ± 0.00554928 (W 0.00243052) | 0.609406 ± 0.0879718 (W 0.00207602) | `!` between-start range over 5% |
| `dist_dht_inplace_a2a/64x64x64/b1` | 4.05549 ± 0.010694 (W 0.011301) | 8.15276 ± 0.0294763 (W 0.00736848) |  |
| `dist_dht_inplace_p2p/32x32x32/b1` | 0.519892 ± 0.00718079 (W 0.00313179) | 0.61125 ± 0.0879288 (W 0.00272392) | `!` between-start range over 5% |
| `dist_dht_inplace_p2p/64x64x64/b1` | 4.07069 ± 0.017919 (W 0.00786053) | 8.14964 ± 0.0691645 (W 0.00722462) |  |
| `dist_dht_p2p/32x32x32/b1` | 0.529212 ± 0.00534475 (W 0.0034926) | 0.614658 ± 0.0579854 (W 0.00276166) | `!` between-start range over 5% |
| `dist_dht_p2p/64x64x64/b1` | 4.14258 ± 0.0248312 (W 0.0108749) | 8.25103 ± 0.0233854 (W 0.00909428) |  |
| `dist_mixed_c2c_r2r_a2a/32x32x32/b1` | 0.527211 ± 0.0046229 (W 0.00309823) | 1.14411 ± 0.00266667 (W 0.00225498) |  |
| `dist_mixed_c2c_r2r_a2a/64x64x64/b1` | 4.88032 ± 0.0286267 (W 0.0139791) | 16.3006 ± 0.200829 (W 0.0132167) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/32x32x32/b1` | 0.504401 ± 0.00691916 (W 0.00259761) | 1.11752 ± 0.00267238 (W 0.00187429) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/64x64x64/b1` | 4.48722 ± 0.0121992 (W 0.0103425) | 15.7494 ± 0.122859 (W 0.00831998) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/32x32x32/b1` | 0.503888 ± 0.00580277 (W 0.00253443) | 1.11769 ± 0.00343506 (W 0.00238406) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/64x64x64/b1` | 4.48799 ± 0.0101476 (W 0.0078547) | 15.7668 ± 0.131032 (W 0.00979637) |  |
| `dist_mixed_c2c_r2r_p2p/32x32x32/b1` | 0.528164 ± 0.00319228 (W 0.00343154) | 1.14577 ± 0.00469445 (W 0.00254247) |  |
| `dist_mixed_c2c_r2r_p2p/64x64x64/b1` | 4.88103 ± 0.0280014 (W 0.0133158) | 16.2869 ± 0.0734718 (W 0.0129916) |  |
| `dist_mixed_r2c_r2r_a2a/32x32x32/b1` | 0.304963 ± 0.00433502 (W 0.00277552) | 0.621654 ± 0.0024306 (W 0.0025556) |  |
| `dist_mixed_r2c_r2r_a2a/64x64x64/b1` | 2.04618 ± 0.0166721 (W 0.00275808) | 6.36308 ± 0.0520183 (W 0.00956511) |  |
| `dist_mixed_r2c_r2r_p2p/32x32x32/b1` | 0.305072 ± 0.00293802 (W 0.0025696) | 0.620339 ± 0.0022606 (W 0.00261842) |  |
| `dist_mixed_r2c_r2r_p2p/64x64x64/b1` | 2.05211 ± 0.0193443 (W 0.00384896) | 6.35887 ± 0.0404819 (W 0.00633909) |  |
| `dist_r2c_a2a/32x32x32/b1` | 0.21567 ± 0.0021163 (W 0.00240432) | 0.459952 ± 0.00311528 (W 0.0026573) |  |
| `dist_r2c_a2a/64x64x64/b1` | 1.44498 ± 0.0104038 (W 0.00432926) | 5.03567 ± 0.0150065 (W 0.00762576) |  |
| `dist_r2c_p2p/32x32x32/b1` | 0.215848 ± 0.00159006 (W 0.00202727) | 0.461118 ± 0.00268935 (W 0.00263157) |  |
| `dist_r2c_p2p/64x64x64/b1` | 1.44662 ± 0.0108417 (W 0.00391052) | 5.04417 ± 0.020793 (W 0.00750861) |  |
| `dist_r2r_dct2_a2a/32x32x32/b1` | 0.658902 ± 0.011049 (W 0.00217302) | 0.845902 ± 0.0321836 (W 0.00194675) | `!` between-start range over 5% |
| `dist_r2r_dct2_a2a/64x64x64/b1` | 5.52194 ± 0.0615694 (W 0.0143235) | 9.99891 ± 0.107027 (W 0.0119919) |  |
| `dist_r2r_dct2_p2p/32x32x32/b1` | 0.65826 ± 0.00653867 (W 0.00238393) | 0.847093 ± 0.0319124 (W 0.00165101) | `!` between-start range over 5% |
| `dist_r2r_dct2_p2p/64x64x64/b1` | 5.52354 ± 0.0732694 (W 0.0136975) | 10.0128 ± 0.0961501 (W 0.00710798) |  |
| `dist_r2r_inplace_a2a/32x32x32/b1` | 0.650909 ± 0.0144885 (W 0.00200169) | 0.838534 ± 0.0587155 (W 0.00198393) | `!` between-start range over 5% |
| `dist_r2r_inplace_a2a/64x64x64/b1` | 5.40692 ± 0.130876 (W 0.0132872) | 9.88632 ± 0.0236184 (W 0.00952803) | `!` between-start range over 5% |
| `dist_r2r_inplace_p2p/32x32x32/b1` | 0.651293 ± 0.00213571 (W 0.00199246) | 0.836684 ± 0.0635617 (W 0.0012681) | `!` between-start range over 5% |
| `dist_r2r_inplace_p2p/64x64x64/b1` | 5.41967 ± 0.125184 (W 0.0117392) | 9.88917 ± 0.0203173 (W 0.00616241) | `!` between-start range over 5% |

## dist-3d, f64, 6T (CPU 16-21, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_a2a/32x32x32/b1` | 0.236669 ± 0.00151976 (W 0.00314329) | 0.569322 ± 0.00262043 (W 0.00408277) |  |
| `dist_c2c_a2a/64x64x64/b1` | 1.8796 ± 0.0141548 (W 0.00664396) | 7.96481 ± 0.0215964 (W 0.0107835) |  |
| `dist_c2c_inplace_a2a/32x32x32/b1` | 0.228965 ± 0.00382584 (W 0.00274685) | 0.562262 ± 0.00277334 (W 0.00331043) | `!` between-start range over 5% |
| `dist_c2c_inplace_a2a/64x64x64/b1` | 1.63994 ± 0.024907 (W 0.00364497) | 8.33084 ± 0.0201008 (W 0.0121384) |  |
| `dist_c2c_inplace_p2p/32x32x32/b1` | 0.222744 ± 0.00358468 (W 0.0013685) | 0.555503 ± 0.000837913 (W 0.00275632) | `!` between-start range over 5% |
| `dist_c2c_inplace_p2p/64x64x64/b1` | 1.5897 ± 0.0228311 (W 0.00425583) | 8.2637 ± 0.0163479 (W 0.00936691) |  |
| `dist_c2c_p2p/32x32x32/b1` | 0.230003 ± 0.00152615 (W 0.00206728) | 0.564188 ± 0.00152455 (W 0.00212436) |  |
| `dist_c2c_p2p/64x64x64/b1` | 1.82728 ± 0.0219702 (W 0.00646595) | 7.93499 ± 0.029066 (W 0.0160663) |  |
| `dist_c2r_a2a/32x32x32/b1` | 0.272508 ± 0.00896404 (W 0.00370616) | 0.442051 ± 0.00620008 (W 0.00460272) | `!` between-start range over 5% |
| `dist_c2r_a2a/64x64x64/b1` | 1.4588 ± 0.0114581 (W 0.00967682) | 4.11526 ± 0.0115927 (W 0.0131568) |  |
| `dist_c2r_p2p/32x32x32/b1` | 0.26904 ± 0.00598639 (W 0.00286405) | 0.433661 ± 0.00620513 (W 0.00266006) | `!` between-start range over 5% |
| `dist_c2r_p2p/64x64x64/b1` | 1.43213 ± 0.00708938 (W 0.004806) | 4.08628 ± 0.00947605 (W 0.00658589) |  |
| `dist_dht_a2a/32x32x32/b1` | 0.403129 ± 0.00155382 (W 0.00342106) | 0.462471 ± 0.0037933 (W 0.00340633) |  |
| `dist_dht_a2a/64x64x64/b1` | 2.8532 ± 0.00733394 (W 0.00372849) | 5.76247 ± 0.048204 (W 0.0138288) |  |
| `dist_dht_inplace_a2a/32x32x32/b1` | 0.400421 ± 0.0043259 (W 0.00337377) | 0.463568 ± 0.00365249 (W 0.00291601) |  |
| `dist_dht_inplace_a2a/64x64x64/b1` | 2.79976 ± 0.00412762 (W 0.0031965) | 5.7129 ± 0.156932 (W 0.00990161) | `!` between-start range over 5% |
| `dist_dht_inplace_p2p/32x32x32/b1` | 0.398343 ± 0.00483552 (W 0.00264847) | 0.459248 ± 0.00211631 (W 0.00266483) |  |
| `dist_dht_inplace_p2p/64x64x64/b1` | 2.77338 ± 0.00765602 (W 0.00340684) | 5.68427 ± 0.0597543 (W 0.00645105) |  |
| `dist_dht_p2p/32x32x32/b1` | 0.402223 ± 0.00172507 (W 0.00288123) | 0.462922 ± 0.00315938 (W 0.00245244) |  |
| `dist_dht_p2p/64x64x64/b1` | 2.82324 ± 0.00830807 (W 0.00369632) | 5.74142 ± 0.0338677 (W 0.00836353) |  |
| `dist_mixed_c2c_r2r_a2a/32x32x32/b1` | 0.427789 ± 0.00459375 (W 0.00361514) | 0.855848 ± 0.00630667 (W 0.00287199) |  |
| `dist_mixed_c2c_r2r_a2a/64x64x64/b1` | 3.32003 ± 0.020893 (W 0.00904955) | 11.1363 ± 0.183445 (W 0.0112891) |  |
| `dist_mixed_c2c_r2r_inplace_a2a/32x32x32/b1` | 0.414575 ± 0.00600942 (W 0.00296063) | 0.835716 ± 0.0375799 (W 0.00256601) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_a2a/64x64x64/b1` | 3.06427 ± 0.017233 (W 0.0101) | 10.8391 ± 0.217975 (W 0.00806611) |  |
| `dist_mixed_c2c_r2r_inplace_p2p/32x32x32/b1` | 0.408013 ± 0.00531876 (W 0.00221511) | 0.829668 ± 0.0355265 (W 0.00188823) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_inplace_p2p/64x64x64/b1` | 3.01845 ± 0.0179461 (W 0.00954721) | 10.8064 ± 0.386244 (W 0.00941689) | `!` between-start range over 5% |
| `dist_mixed_c2c_r2r_p2p/32x32x32/b1` | 0.422019 ± 0.00355593 (W 0.00269479) | 0.846404 ± 0.00378858 (W 0.00245605) |  |
| `dist_mixed_c2c_r2r_p2p/64x64x64/b1` | 3.27985 ± 0.042605 (W 0.0143183) | 11.1028 ± 0.172837 (W 0.0152971) |  |
| `dist_mixed_r2c_r2r_a2a/32x32x32/b1` | 0.269765 ± 0.00238496 (W 0.00272082) | 0.489646 ± 0.00529385 (W 0.00494338) |  |
| `dist_mixed_r2c_r2r_a2a/64x64x64/b1` | 1.45081 ± 0.00801826 (W 0.00620009) | 4.37605 ± 0.046672 (W 0.0155288) |  |
| `dist_mixed_r2c_r2r_p2p/32x32x32/b1` | 0.268286 ± 0.00184191 (W 0.00213578) | 0.486343 ± 0.00735415 (W 0.00328313) |  |
| `dist_mixed_r2c_r2r_p2p/64x64x64/b1` | 1.43252 ± 0.00771399 (W 0.00421835) | 4.3527 ± 0.0366475 (W 0.00545639) |  |
| `dist_r2c_a2a/32x32x32/b1` | 0.196096 ± 0.00172885 (W 0.0029062) | 0.365918 ± 0.00175557 (W 0.00386384) |  |
| `dist_r2c_a2a/64x64x64/b1` | 1.0216 ± 0.0119225 (W 0.00821371) | 3.46365 ± 0.0112945 (W 0.0108139) |  |
| `dist_r2c_p2p/32x32x32/b1` | 0.196067 ± 0.000989914 (W 0.00234419) | 0.36435 ± 0.00171062 (W 0.0025308) |  |
| `dist_r2c_p2p/64x64x64/b1` | 1.01172 ± 0.0113957 (W 0.00279621) | 3.4487 ± 0.0127587 (W 0.00928306) |  |
| `dist_r2r_dct2_a2a/32x32x32/b1` | 0.494679 ± 0.00452058 (W 0.00328216) | 0.623869 ± 0.00336505 (W 0.00441902) |  |
| `dist_r2r_dct2_a2a/64x64x64/b1` | 3.74859 ± 0.0422533 (W 0.0125138) | 6.95873 ± 0.103815 (W 0.0119363) |  |
| `dist_r2r_dct2_p2p/32x32x32/b1` | 0.495985 ± 0.00706989 (W 0.00240737) | 0.620772 ± 0.00483286 (W 0.00234682) |  |
| `dist_r2r_dct2_p2p/64x64x64/b1` | 3.7379 ± 0.0464623 (W 0.0128814) | 6.95067 ± 0.102307 (W 0.00775939) |  |
| `dist_r2r_inplace_a2a/32x32x32/b1` | 0.492827 ± 0.0100598 (W 0.00348435) | 0.617601 ± 0.0236386 (W 0.00313464) | `!` between-start range over 5% |
| `dist_r2r_inplace_a2a/64x64x64/b1` | 3.71116 ± 0.0803103 (W 0.0113963) | 6.90034 ± 0.0742743 (W 0.010807) | `!` between-start range over 5% |
| `dist_r2r_inplace_p2p/32x32x32/b1` | 0.489438 ± 0.00523955 (W 0.00225817) | 0.615305 ± 0.0261199 (W 0.00227714) | `!` between-start range over 5% |
| `dist_r2r_inplace_p2p/64x64x64/b1` | 3.69552 ± 0.076664 (W 0.00820059) | 6.87755 ± 0.0654893 (W 0.00742827) | `!` between-start range over 5% |

## dist-len1, f32, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2r_a2a/1x24x24/b1` | 0.087351 ± 0.000173634 (W 0.000976268) | 0.0858025 ± 0.000382539 (W 0.00125151) |  |
| `dist_c2r_p2p/1x24x24/b1` | 0.091215 ± 0.000548089 (W 0.00122509) | 0.0900285 ± 0.000648886 (W 0.000758302) |  |
| `dist_r2c_a2a/1x24x24/b1` | 0.075809 ± 0.000298824 (W 0.00110365) | 0.074544 ± 0.000697446 (W 0.000440765) |  |
| `dist_r2c_p2p/1x24x24/b1` | 0.0787735 ± 0.00047847 (W 0.0008508) | 0.0783795 ± 0.000297792 (W 0.000917355) |  |

## dist-len1, f32, 4T (CPU 16-19, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2r_a2a/1x24x24/b1` | 0.08596 ± 0.000965351 (W 0.00153008) | 0.0883905 ± 0.0015631 (W 0.00120043) |  |
| `dist_c2r_p2p/1x24x24/b1` | 0.0860105 ± 0.00116215 (W 0.000938154) | 0.0887525 ± 0.00192164 (W 0.00117664) | `!` between-start range over 5% |
| `dist_r2c_a2a/1x24x24/b1` | 0.0682335 ± 0.00122743 (W 0.00360082) | 0.07103 ± 0.000897502 (W 0.00259978) |  |
| `dist_r2c_p2p/1x24x24/b1` | 0.068749 ± 0.00120389 (W 0.00179866) | 0.071736 ± 0.00064622 (W 0.000776079) |  |

## dist-len1, f32, 6T (CPU 16-21, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2r_a2a/1x24x24/b1` | 0.111414 ± 0.000768266 (W 0.00153863) | 0.114723 ± 0.000666234 (W 0.00181595) |  |
| `dist_c2r_p2p/1x24x24/b1` | 0.110576 ± 0.000850194 (W 0.00137606) | 0.113901 ± 0.00116655 (W 0.0017589) |  |
| `dist_r2c_a2a/1x24x24/b1` | 0.0824415 ± 0.000967408 (W 0.00397753) | 0.0834505 ± 0.00112276 (W 0.00428629) |  |
| `dist_r2c_p2p/1x24x24/b1` | 0.082677 ± 0.000578363 (W 0.00122422) | 0.084116 ± 0.00060725 (W 0.00119963) |  |

## dist-len1, f64, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2r_a2a/1x24x24/b1` | 0.0885135 ± 0.000517605 (W 0.00129507) | 0.142463 ± 0.000713488 (W 0.00139571) |  |
| `dist_c2r_p2p/1x24x24/b1` | 0.091994 ± 0.000436947 (W 0.0014095) | 0.146189 ± 0.000602712 (W 0.00154567) |  |
| `dist_r2c_a2a/1x24x24/b1` | 0.076846 ± 0.00052298 (W 0.000690237) | 0.120615 ± 0.000297578 (W 0.00149644) |  |
| `dist_r2c_p2p/1x24x24/b1` | 0.0793495 ± 0.000391608 (W 0.000758803) | 0.123894 ± 0.000344932 (W 0.00160659) |  |

## dist-len1, f64, 4T (CPU 16-19, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2r_a2a/1x24x24/b1` | 0.0864845 ± 0.000949949 (W 0.00153796) | 0.116407 ± 0.00135836 (W 0.0014291) |  |
| `dist_c2r_p2p/1x24x24/b1` | 0.085986 ± 0.00109539 (W 0.00172886) | 0.115775 ± 0.00102625 (W 0.00155673) |  |
| `dist_r2c_a2a/1x24x24/b1` | 0.0694915 ± 0.000898494 (W 0.00126118) | 0.092666 ± 0.000751286 (W 0.00104337) |  |
| `dist_r2c_p2p/1x24x24/b1` | 0.0689925 ± 0.00079645 (W 0.00193302) | 0.092733 ± 0.0014258 (W 0.00167317) |  |

## dist-len1, f64, 6T (CPU 16-21, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2r_a2a/1x24x24/b1` | 0.113368 ± 0.000603532 (W 0.00201383) | 0.142155 ± 0.00109478 (W 0.00166848) |  |
| `dist_c2r_p2p/1x24x24/b1` | 0.112208 ± 0.000619463 (W 0.00161349) | 0.140299 ± 0.00102129 (W 0.00151928) |  |
| `dist_r2c_a2a/1x24x24/b1` | 0.084254 ± 0.000816149 (W 0.00137008) | 0.100608 ± 0.000618304 (W 0.00124882) |  |
| `dist_r2c_p2p/1x24x24/b1` | 0.08462 ± 0.000992716 (W 0.00151711) | 0.100694 ± 0.000560063 (W 0.00154028) |  |

## dist-rank9, f32, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_rank9_a2a/12x12x12/b2` | 0.0623405 ± 0.000687113 (W 0.000636477) | 0.104069 ± 0.000451903 (W 0.00125809) |  |
| `dist_c2c_rank9_inplace_a2a/12x12x12/b2` | 0.0594985 ± 6.3303e-05 (W 0.000730916) | 0.101688 ± 0.00033707 (W 0.000991461) |  |
| `dist_c2c_rank9_inplace_p2p/12x12x12/b2` | 0.0619865 ± 0.000121906 (W 0.000536857) | 0.104066 ± 0.000511211 (W 0.00108062) |  |
| `dist_c2c_rank9_p2p/12x12x12/b2` | 0.064809 ± 0.000601021 (W 0.00071309) | 0.106573 ± 0.000353416 (W 0.00130841) |  |

## dist-rank9, f32, 4T (CPU 16-19, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_rank9_a2a/12x12x12/b2` | 0.0593515 ± 0.000747732 (W 0.0026993) | 0.070419 ± 0.000783232 (W 0.00388987) |  |
| `dist_c2c_rank9_inplace_a2a/12x12x12/b2` | 0.0582805 ± 0.000728316 (W 0.000688553) | 0.0703685 ± 0.000873189 (W 0.0016891) |  |
| `dist_c2c_rank9_inplace_p2p/12x12x12/b2` | 0.0589705 ± 0.000541844 (W 0.000815757) | 0.0705005 ± 0.000707998 (W 0.000861022) |  |
| `dist_c2c_rank9_p2p/12x12x12/b2` | 0.0598265 ± 0.000412727 (W 0.000652356) | 0.0711075 ± 0.000588625 (W 0.000686817) |  |

## dist-rank9, f32, 6T (CPU 16-21, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_rank9_a2a/12x12x12/b2` | 0.0770475 ± 0.000491835 (W 0.00369227) | 0.084543 ± 0.000824957 (W 0.00333497) |  |
| `dist_c2c_rank9_inplace_a2a/12x12x12/b2` | 0.075951 ± 0.000305312 (W 0.00164394) | 0.083959 ± 0.000720485 (W 0.00132613) |  |
| `dist_c2c_rank9_inplace_p2p/12x12x12/b2` | 0.076544 ± 0.000458484 (W 0.000746578) | 0.084187 ± 0.000354674 (W 0.00104524) |  |
| `dist_c2c_rank9_p2p/12x12x12/b2` | 0.0768125 ± 0.00049755 (W 0.00119229) | 0.084234 ± 0.000460377 (W 0.00123374) |  |

## dist-rank9, f64, 1T (CPU 16, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_rank9_a2a/12x12x12/b2` | 0.072488 ± 0.000665503 (W 0.0011304) | 0.250751 ± 0.00215959 (W 0.00159793) |  |
| `dist_c2c_rank9_inplace_a2a/12x12x12/b2` | 0.06882 ± 0.00241183 (W 0.0011199) | 0.250955 ± 0.00183665 (W 0.00162897) | `!` between-start range over 5% |
| `dist_c2c_rank9_inplace_p2p/12x12x12/b2` | 0.071054 ± 0.00226408 (W 0.000633364) | 0.25324 ± 0.00187833 (W 0.00146829) | `!` between-start range over 5% |
| `dist_c2c_rank9_p2p/12x12x12/b2` | 0.074679 ± 0.000627108 (W 0.000176661) | 0.253866 ± 0.00243478 (W 0.00155788) |  |

## dist-rank9, f64, 4T (CPU 16-19, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_rank9_a2a/12x12x12/b2` | 0.0731045 ± 0.000542255 (W 0.00134019) | 0.118175 ± 0.000469143 (W 0.0015133) |  |
| `dist_c2c_rank9_inplace_a2a/12x12x12/b2` | 0.071952 ± 0.00142725 (W 0.0016579) | 0.118344 ± 0.00113266 (W 0.00145494) | `!` between-start range over 5% |
| `dist_c2c_rank9_inplace_p2p/12x12x12/b2` | 0.0726685 ± 0.000453401 (W 0.00165639) | 0.119421 ± 0.00103775 (W 0.00147397) |  |
| `dist_c2c_rank9_p2p/12x12x12/b2` | 0.0737075 ± 0.00126745 (W 0.00182406) | 0.118488 ± 0.000815179 (W 0.00155162) | `!` between-start range over 5% |

## dist-rank9, f64, 6T (CPU 16-21, declared, verified in the measured process)

| case | rustfft (ms) | fftw (ms) | notes |
|---|---|---|
| `dist_c2c_rank9_a2a/12x12x12/b2` | 0.084641 ± 0.000700027 (W 0.00134624) | 0.11491 ± 0.00091545 (W 0.00186387) |  |
| `dist_c2c_rank9_inplace_a2a/12x12x12/b2` | 0.0844005 ± 0.000884462 (W 0.00125511) | 0.115016 ± 0.00155781 (W 0.0015841) |  |
| `dist_c2c_rank9_inplace_p2p/12x12x12/b2` | 0.0855075 ± 0.000751269 (W 0.00112096) | 0.115283 ± 0.00130403 (W 0.00204186) |  |
| `dist_c2c_rank9_p2p/12x12x12/b2` | 0.085124 ± 0.000826419 (W 0.00134835) | 0.116352 ± 0.00101558 (W 0.00173052) |  |

Repeated process sets describe observed repeatability under the recorded order schedule; they are not a paired baseline/candidate experiment and do not establish equal performance between engines.
