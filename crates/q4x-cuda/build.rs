use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=src/kernels");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=Q4X_KDEFS");

    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("q4x.fatbin");
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        std::fs::write(&out, []).unwrap();
        return;
    }

    let nvcc = env::var("NVCC").unwrap_or_else(|_| {
        for p in [
            "/usr/local/cuda/bin/nvcc",
            "/usr/local/cuda-13/bin/nvcc",
            "/opt/cuda/bin/nvcc",
        ] {
            if std::path::Path::new(p).exists() {
                return p.to_string();
            }
        }
        "nvcc".to_string()
    });

    // Target SM86 (RTX 3090 on .102) by default; override via CUDA_ARCHS="86,89,120"
    let archs = env::var("CUDA_ARCHS").unwrap_or_else(|_| "86".into());

    compile(&nvcc, &archs, "q4x.cu", &out);
    // Compile only the MoE kernels a second time. The default engine never loads this module.
    compile(&nvcc, &archs, "moe16.cu", &out.with_file_name("moe16.fatbin"));
}

fn compile(nvcc: &str, archs: &str, source: &str, out: &std::path::Path) {
    let mut cmd = Command::new(nvcc);
    cmd.args([
        "--fatbin",
        "-std=c++17",
        "-O3",
        "--prec-div=true",
        "--prec-sqrt=true",
        "-lineinfo",
        "-Isrc/kernels",
    ]);
    for a in archs.split(',') {
        let a = a.trim();
        if !a.is_empty() {
            cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
        }
    }
    if let Ok(d) = env::var("Q4X_KDEFS") {
        cmd.args(d.split_whitespace());
    }
    cmd.arg(format!("src/kernels/{source}")).arg("-o").arg(out);

    let st = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke nvcc ({nvcc}): {e}"));
    assert!(st.success(), "q4x CUDA kernel compilation failed");
}
