# Local timing noise during E0

For [pencil-rs #235](https://github.com/tensor4all/pencil-rs/issues/235), the two-set local T0 remained inconclusive even with CPU 16 fixed and the shared L3 reserved from other userspace processes. On the Xeon Gold 6226R with Rust 1.96.0 release, the two set medians for the f64 FFTW DHT at length 64 and batch 64 were `0.143756 ms` and `0.163018 ms`. Both sets were stable internally, but their relative half-range was `6.28%`, over the existing `5%` noise limit. This was a T0 self-check, not a comparison against a migration candidate.

New local recordings use the eight-set estimator from `pencil-distributed`. More sets let the checker distinguish an isolated slow set from a slow majority. Local post-run busy retries still disqualify the whole run. The grid, numerical checks, allocation rules, and acceptance thresholds stay the same.

A suite-wide cutover alone would reject the already-published two-set T0. Keep its original self-check only for the recorded path and evidence digest. Do not assign a new suite ID or treat the old T0 as eligible for a new pairing. The historical data and pages remain unchanged.

The checker passes the actual published T0 and the repository's historical reports. Tests reject a mismatched legacy digest, a new two-set recording, and a local busy-after retry under the eight-set rule. These checks do not establish that the next live run will pass. Fresh T0 and candidate recordings follow only after the policy lands. See the [timing policy](../timing-policy.md) for the estimator and guard rules.
