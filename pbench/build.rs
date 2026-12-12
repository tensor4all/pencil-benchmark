const EXPECTED: &str = "t0-local, tenferro or tenferro-e2";

fn main() {
    println!("cargo:rerun-if-env-changed=PBENCH_MEASURED_API");
    println!("cargo:rustc-check-cfg=cfg(measured_tenferro)");
    println!("cargo:rustc-check-cfg=cfg(measured_e2)");
    match std::env::var("PBENCH_MEASURED_API") {
        Err(std::env::VarError::NotPresent) => {}
        Ok(name) if name == "t0-local" => {}
        Ok(name) if name == "tenferro" => println!("cargo:rustc-cfg=measured_tenferro"),
        Ok(name) if name == "tenferro-e2" => {
            println!("cargo:rustc-cfg=measured_tenferro");
            println!("cargo:rustc-cfg=measured_e2");
        }
        Ok(name) => panic!("unknown PBENCH_MEASURED_API={name:?}; expected {EXPECTED}"),
        Err(err) => panic!("unreadable PBENCH_MEASURED_API ({err}); expected {EXPECTED}"),
    }
}
