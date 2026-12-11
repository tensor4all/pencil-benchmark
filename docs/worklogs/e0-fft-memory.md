# E0 FFT memory accounting

E0 changes who owns the FFT plans and scratch. The acceptance check keeps the measured Rust heap peak visible. It compares the old and new FFT owners separately for the exact [`pencil-rs#235`](https://github.com/tensor4all/pencil-rs/issues/235) transition. The release `gates` command on the clean source still owns the raw measurement. No diagnostic build is a timed arm.

The calibration uses old `26c11b0275b19c76314bd4e845537907de28d997` and new `b4fa9b03bef4e0448cf1eb0bb3b685075eadd4cf`, with measurement sources from `b91df7227768dc8887573f7389d12371192c8858`. The environment is `shimanto`, profile `xeon6226r-cpu`, Rust 1.96.0, Open MPI 5.0.10, and FFTW 3.3.10. The observation build adds Rust heap measurements to the same release profile. It checks constructors and retained scratch in the old wrapper, including when the temporary RustFFT plan in `with_fftw` is dropped. It checks the executor, warm-up, and inline FFT plan fields in the new wrapper. Both copies record their owner bytes by cell, rank, and execution order. Neither changes tenferro or the native FFTW plan.

The 288 spectral cells cover f32/f64, RustFFT/FFTW, 1/4/6 ranks, Alltoallv/P2P, both main sizes, length one, and logical rank nine. In all 1,848 rank windows, the new allocation snapshots match the allocation trace. Both release arms reproduce the clean raw peak and execution allocations. FFTW load and install retain 336 Rust bytes per native window on this build. The checker reads the measured amount, not a constant. The result does not include C allocations inside MPI or FFTW. The accounting itself has no timing verdict.

`scripts/calibrate_e0_fft_memory.py` packs the checked `by-rank.tsv` and the matching `gates` and `info` outputs from the clean and observation builds. It checks the library commit and dirty flag against `pbench info`. The observation run records the binary hashes and allocation traces separately. The observation record puts `t0_fft_heap`, `t0_fft_inline`, `candidate_fft_heap`, `candidate_fft_inline`, `candidate_provider`, and the two raw peaks in the same rank and direction row. The program refuses a changed grid, missing row, build mismatch, or any difference in the non-timing gate fields between the clean and observation builds. Review the scope of the allocation trace before approving a new digest. The committed `benchmarks/e0-fft-memory.json` and its pin in `benchmarks/t0-gates.yaml` are specific to this transition. Do not reuse the split for another revision. Collect the fresh baseline and candidate timing evidence using the existing recording policy.

For the E0 distributed candidate, the suite already declares native R2R and DHT unsupported until E2. Use the manual `--no-publish` flow and record this exact `gate_waivers.yaml` before checking the candidate. It covers only the declared native skips, not any spectral FFT cell or CPU row.

```yaml
allow_newly_skipped:
  - '^dist-3d/dist_(r2r_(dct2|inplace)|dht(_inplace)?)_(a2a|p2p)/(f32|f64)//(32/32/32|64/64/64)/1/fftw/(1|4|6)$'
```
