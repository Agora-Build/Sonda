use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let Some(root) = env::var_os("LIBTORCH") else {
        return;
    };
    let cuda = PathBuf::from(root).join("lib/libtorch_cuda.so");
    if cuda.is_file() {
        // LibTorch registers its CUDA kernels when this library is loaded.
        println!(
            "cargo:rustc-link-arg=-Wl,--no-as-needed,{},--as-needed",
            cuda.display()
        );
    }
}
