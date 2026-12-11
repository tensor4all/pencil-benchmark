//! Selects the measured `c2c_nd_inplace` backend compiled into `pbench`.
//!
//! `scripts/build_for_pencil_rev.sh` sets `PBENCH_MEASURED_API` from the measured
//! `pencil-rs` checkout; every other build (plain `cargo fmt`/`clippy`/`test`) leaves it
//! unset and gets the `T0` backend. An unknown value is rejected instead of falling back.

fn main() {
    println!("cargo:rerun-if-env-changed=PBENCH_MEASURED_API");
    println!("cargo:rustc-check-cfg=cfg(measured_tenferro)");
    match std::env::var("PBENCH_MEASURED_API") {
        // Unset keeps plain `cargo` builds on the committed `T0` fixture.
        Err(std::env::VarError::NotPresent) => {}
        Ok(name) if name == "t0-local" => {}
        Ok(name) if name == "tenferro" => println!("cargo:rustc-cfg=measured_tenferro"),
        Ok(name) => panic!("unknown PBENCH_MEASURED_API={name:?}; expected t0-local or tenferro"),
        Err(err) => panic!("unreadable PBENCH_MEASURED_API ({err}); expected t0-local or tenferro"),
    }
}
