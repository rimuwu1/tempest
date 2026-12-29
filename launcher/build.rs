use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=assets/tempest.ico");
    println!("cargo:rerun-if-changed=assets/tempest.rc");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let res_path = out_dir.join("tempest.res");
    let rc_status = Command::new("rc.exe")
        .args(["/nologo", "/fo"])
        .arg(&res_path)
        .arg("assets/tempest.rc")
        .status();

    if let Ok(st) = rc_status {
        if st.success() {
            println!("cargo:rustc-link-arg-bins={}", res_path.display());
        } else {
            println!("cargo:warning=rc.exe failed to compile assets/tempest.rc");
        }
    } else {
        println!("cargo:warning=rc.exe not found; skipping embedded Windows icon");
    }
}
