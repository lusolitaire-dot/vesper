use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=VESPER_NET");
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let net_path = match std::env::var("VESPER_NET") {
        Ok(p) if !p.trim().is_empty() => {
            let pb = PathBuf::from(p);
            if pb.is_absolute() {
                pb
            } else {
                manifest_dir.join(pb)
            }
        }
        _ => manifest_dir.join("tools/nets/tempest-screlu-1024x10hm-v2.bin"),
    };
    println!("cargo:rustc-env=VESPER_EMBED_NET={}", net_path.display());
}
