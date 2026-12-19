use std::process::Command;

fn main() {
    // Never exists, so cargo reruns this script on every build.
    println!("cargo:rerun-if-changed=.strata-always-rerun");
    let commit = Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());

    println!("cargo:rustc-env=STRATA_GIT_COMMIT={commit}");
}
