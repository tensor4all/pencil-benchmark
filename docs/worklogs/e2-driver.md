# E2 benchmark driver

[The E2 API](https://github.com/tensor4all/pencil-rs/pull/278) removes the local plans, mixed plans and `pencil-fftw`. The campaign still needs to build the original T0. The builder selects the API from the measured checkout instead of changing the campaign pin or adding a second driver. Plain Cargo checks keep the T0 dependencies. The E2 test fixture in CI is independent of that pin.

The staged E2 build uses the measured checkout's three tenferro dependencies. It must not resolve `pencil-fftw`. The codegen fingerprint omits the automatic checkout path for that retired crate. The archived lock still identifies the resolved packages. A different patch source or version changes the fingerprint.

Local 1D transforms borrow `[length, batch]` column-major buffers. The executor prepares both directions in the plan window before seeding the inputs. For length one, the pinned CPU pool releases capacity-one buffers. A short transform leaves reusable scratch for the affected paths. Without it the native single-precision C2C check failed in both execution orders.

The distributed driver keeps the original cell names, layouts, transport accounting and forward checks. It reports the retired mixed families as skipped. The checker does not grant an automatic waiver. The [E1 handoff](https://github.com/tensor4all/pencil-rs/blob/fdec2b9c5baa270f6d8792ac0670f43449532900/docs/worklogs/fft-legacy-removal.md#benchmark-handoff) gives the exact scope for a predeclared comparison. E2 needs no native real-to-real waiver.

Untimed release checks on `shimanto` used Rust 1.96.0, Open MPI 5.0.10, FFTW 3.3.10 and both precisions. T0 `26c11b0` verified 800 cells and skipped 8. E0 `b4fa9b0` verified 704 and skipped 104. E2 `407b084` verified 656 and skipped 152. The 144 additional skips relative to T0 matched the six retired families exactly. All 96 distributed native real-to-real cases ran at E2. Separate checks observed both FFTW execution symbols for DCT and DHT and neither on the CPU controls.

The raw memory peak includes plan preparation. The existing empty-engine rule applies per rank and window. FFTW installation and plan storage stay in the E2 comparison. The separate E0 calibration cannot be reused. An untimed verification does not establish a peak or runtime verdict. Both require fresh, matching recordings under the [timing policy](../timing-policy.md).
