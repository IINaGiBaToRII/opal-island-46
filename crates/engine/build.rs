use std::path::Path;
use std::process::Command;

const EXTRA_DIRS: &[&str] = &[];

fn git(args: &[&str]) -> Option<String> {
    let mut c = Command::new("git");
    for v in ["GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_PREFIX"] {
        c.env_remove(v);
    }
    let o = c.arg("-C").arg("../..").args(args).output().ok().filter(|o| o.status.success())?;
    Some(String::from_utf8_lossy(&o.stdout).trim().to_string())
}

fn main() {
    println!("cargo:rerun-if-env-changed=RUNNER_BUILD");
    let extra: Vec<String> = EXTRA_DIRS.iter().map(|d| format!("../../{d}")).collect();
    for p in ["../../BUILD_TAG", "../../.git/HEAD", "../../.git/logs/HEAD", "../../.git/index", "src"].into_iter().chain(extra.iter().map(|s| s.as_str())) {
        if Path::new(p).exists() {
            println!("cargo:rerun-if-changed={p}");
        }
    }
    if let Some(gd) = git(&["rev-parse", "--absolute-git-dir"]) {
        for f in ["HEAD", "logs/HEAD", "index"] {
            let p = Path::new(&gd).join(f);
            if p.exists() {
                println!("cargo:rerun-if-changed={}", p.display());
            }
        }
    }
    let tag = std::env::var("RUNNER_BUILD")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && s != "unknown")
        .or_else(|| std::fs::read_to_string("../../BUILD_TAG").ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()))
        .or_else(|| {
            let h = git(&["rev-parse", "--short=10", "HEAD"]).filter(|s| !s.is_empty())?;
            let mut st = vec!["status", "--porcelain", "--", "crates"];
            st.extend_from_slice(EXTRA_DIRS);
            st.extend_from_slice(&["Cargo.toml", "Cargo.lock"]);
            let dirty = git(&st).is_some_and(|s| !s.is_empty());
            Some(if dirty { format!("{h}-dirty") } else { h })
        })
        .unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=RUNNER_BUILD_HASH={tag}");
    println!("cargo:rerun-if-env-changed=RUNNER_BUILD_UNIX");
    let built = std::env::var("RUNNER_BUILD_UNIX")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .or_else(|| git(&["log", "-1", "--format=%ct", "HEAD"]).and_then(|s| s.parse::<u64>().ok()))
        .unwrap_or(0);
    println!("cargo:rustc-env=RUNNER_BUILD_UNIX={built}");
    println!("cargo:rustc-check-cfg=cfg(runner_jobs_embed)");
    jobs_embed();
}

fn jobs_embed() {}
