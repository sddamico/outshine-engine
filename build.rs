use std::{
    env,
    error::Error,
    path::{Path, PathBuf},
    process::Command,
};

fn main() -> Result<(), Box<dyn Error>> {
    let cuda = env::var("CUDA_HOME").unwrap_or_else(|_| {
        let installed = ["/opt/cuda", "/usr/local/cuda"].into_iter();
        let mut installed = installed.filter(|home| Path::new(home).join("bin/nvcc").exists());
        installed.next().unwrap_or("/opt/cuda").into()
    });
    let out = PathBuf::from(env::var_os("OUT_DIR").ok_or("OUT_DIR is not set")?);
    let object = out.join("kernels.o");
    run(Command::new(format!("{cuda}/bin/nvcc"))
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
        .arg(&object))?;
    run(Command::new("ar")
        .arg("crs")
        .arg(out.join("liboutshine_cuda.a"))
        .arg(object))?;
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native={cuda}/lib64");
    println!("cargo:rustc-link-lib=static=outshine_cuda");
    for lib in ["cudart", "cublasLt", "cublas", "stdc++"] {
        println!("cargo:rustc-link-lib={lib}");
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,{cuda}/lib64");
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    Ok(())
}
fn run(command: &mut Command) -> Result<(), Box<dyn Error>> {
    let program = command.get_program().display().to_string();
    let status = command
        .status()
        .map_err(|error| format!("{program} cannot run: {error}"))?;
    if !status.success() {
        return Err(format!("{program} failed: {status}").into());
    }
    Ok(())
}
