use std::{env, path::PathBuf, process::Command};

fn main() {
    let cuda = env::var("CUDA_HOME").unwrap_or_else(|_| "/opt/cuda".into());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let object = out.join("kernels.o");
    let status = Command::new(format!("{cuda}/bin/nvcc"))
        .args([
            "-std=c++17",
            "-O3",
            "-gencode",
            "arch=compute_120a,code=sm_120a",
            "-Xcompiler",
            "-fPIC",
            "-c",
            "kernels/engine.cu",
            "-o",
        ])
        .arg(&object)
        .status()
        .expect("CUDA compiler unavailable");
    assert!(status.success(), "CUDA compilation failed");
    assert!(
        Command::new("ar")
            .arg("crs")
            .arg(out.join("libglimmer_cuda.a"))
            .arg(object)
            .status()
            .unwrap()
            .success()
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native={cuda}/lib64");
    println!("cargo:rustc-link-lib=static=glimmer_cuda");
    for lib in ["cudart", "cublasLt", "cublas", "stdc++"] {
        println!("cargo:rustc-link-lib={lib}");
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,{cuda}/lib64");
    println!("cargo:rerun-if-changed=kernels/engine.cu");
    println!("cargo:rerun-if-changed=kernels/chunk_attention.cuh");
    println!("cargo:rerun-if-changed=kernels/terms.cuh");
    println!("cargo:rerun-if-changed=kernels/bulk.cuh");
    println!("cargo:rerun-if-changed=kernels/term_gemm.cuh");
    println!("cargo:rerun-if-changed=kernels/mlp.cuh");
    println!("cargo:rerun-if-changed=kernels/mlp_nibble.cuh");
    println!("cargo:rerun-if-changed=kernels/mlp_radix.cuh");
    println!("cargo:rerun-if-changed=kernels/head_f4e.cuh");
    println!("cargo:rerun-if-changed=kernels/verify.cuh");
    println!("cargo:rerun-if-changed=kernels/verify_lane.cuh");
    println!("cargo:rerun-if-changed=kernels/w4a16_gemm.cuh");
    println!("cargo:rerun-if-changed=kernels/draft.cuh");
    println!("cargo:rerun-if-changed=kernels/sampling.cuh");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
}
