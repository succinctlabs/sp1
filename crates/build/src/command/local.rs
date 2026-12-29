use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

use crate::{BuildArgs, WarningLevel, HELPER_TARGET_SUBDIR};
use cargo_metadata::{camino::Utf8PathBuf, semver};
use dirs::home_dir;

use super::utils::{get_program_build_args, get_rust_compiler_flags};

/// Returns `true` if `cargo_version` unconditionally passes `-C embed-metadata=no` (>= 1.103)
/// while `rustc_version` does not support `-C embed-metadata` (< 1.101).
fn needs_older_cargo_for_embed_metadata(
    rustc_version: &semver::Version,
    cargo_version: &semver::Version,
) -> bool {
    (rustc_version.major, rustc_version.minor) < (1, 101)
        && (cargo_version.major, cargo_version.minor) >= (1, 103)
}

fn parse_tool_version(stdout: &str) -> Option<semver::Version> {
    stdout.split_whitespace().nth(1).and_then(|s| semver::Version::parse(s).ok())
}

fn cargo_version(cargo_bin: &Path) -> Option<semver::Version> {
    let output = Command::new(cargo_bin).arg("--version").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8(output.stdout).ok()?;
    parse_tool_version(&stdout)
}

fn rustup_cargo_for_toolchain(toolchain: &str) -> Option<PathBuf> {
    let output =
        Command::new("rustup").args(["which", "--toolchain", toolchain, "cargo"]).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8(output.stdout).ok()?;
    let path = path.trim();
    if path.is_empty() {
        return None;
    }
    Some(PathBuf::from(path))
}

/// Cargo 1.103+ passes `-C embed-metadata=no` unconditionally for rlibs, which older `succinct`
/// `rustc` toolchains (< 1.101) reject with `unknown codegen option: embed-metadata`.
/// When that mismatch is detected, fall back to an installed rustup toolchain's `cargo` (< 1.103),
/// preferring `stable`.
fn select_cargo_bin(rustc_version: &semver::Version) -> Option<PathBuf> {
    if (rustc_version.major, rustc_version.minor) >= (1, 101) {
        return None;
    }

    let active_cargo = Path::new("cargo");
    let active_version = cargo_version(active_cargo)?;
    if !needs_older_cargo_for_embed_metadata(rustc_version, &active_version) {
        return None;
    }

    let mut candidates = vec!["stable".to_string()];
    if let Ok(output) = Command::new("rustup").args(["toolchain", "list"]).output() {
        if output.status.success() {
            if let Ok(stdout) = String::from_utf8(output.stdout) {
                for line in stdout.lines() {
                    if let Some(name) = line.split_whitespace().next() {
                        if name != super::TOOLCHAIN_NAME && !candidates.iter().any(|c| c == name) {
                            candidates.push(name.to_string());
                        }
                    }
                }
            }
        }
    }

    for toolchain in candidates {
        if let Some(bin) = rustup_cargo_for_toolchain(&toolchain) {
            if let Some(ver) = cargo_version(&bin) {
                if !needs_older_cargo_for_embed_metadata(rustc_version, &ver) {
                    return Some(bin);
                }
            }
        }
    }

    None
}

#[allow(clippy::uninlined_format_args)]
/// Get the command to build the program locally.
pub(crate) fn create_local_command(
    args: &BuildArgs,
    program_dir: &Utf8PathBuf,
    program_metadata: &cargo_metadata::Metadata,
) -> Command {
    let parsed_version = {
        let output = Command::new("rustc")
            .arg("--version")
            .env("RUSTUP_TOOLCHAIN", super::TOOLCHAIN_NAME)
            .output()
            .expect("rustc --version should succeed");

        if !output.status.success() {
            panic!(
                "Failed to run rustc --version {:?}\n{:?}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }

        let stdout_string =
            String::from_utf8(output.stdout).expect("Can't parse rustc --version stdout");

        if matches!(args.warning_level, WarningLevel::All) {
            println!("cargo:warning=rustc +succinct --version: {stdout_string:?}");
        }

        super::utils::parse_rustc_version(&stdout_string)
    };

    let cargo_override = select_cargo_bin(&parsed_version);
    let mut command = match &cargo_override {
        Some(cargo_bin) => Command::new(cargo_bin),
        None => Command::new("cargo"),
    };
    if let Some(cargo_bin) = &cargo_override {
        command.env("CARGO", cargo_bin);
    }

    let canonicalized_program_dir =
        program_dir.canonicalize().expect("Failed to canonicalize program directory");

    // If CC_riscv32im_succinct_zkvm_elf is not set, set it to the default C++ toolchain
    // downloaded by 'sp1up --c-toolchain'.
    if env::var("CC_riscv32im_succinct_zkvm_elf").is_err() {
        if let Some(home_dir) = home_dir() {
            let cc_path = home_dir.join(".sp1").join("bin").join("riscv32-unknown-elf-gcc");
            if cc_path.exists() {
                command.env("CC_riscv32im_succinct_zkvm_elf", cc_path);
            }
        }
    }

    // If CC_riscv64im_succinct_zkvm_elf is not set, set it to the default C++ toolchain
    // downloaded by 'sp1up --c-toolchain'.
    if env::var("CC_riscv64im_succinct_zkvm_elf").is_err() {
        if let Some(home_dir) = home_dir() {
            let cc_path = home_dir.join(".sp1").join("bin").join("riscv64-unknown-elf-gcc");
            if cc_path.exists() {
                command.env("CC_riscv64im_succinct_zkvm_elf", cc_path);
            }
        }
    }

    let rustc_bin = {
        let output = Command::new("rustc")
            .env("RUSTUP_TOOLCHAIN", super::TOOLCHAIN_NAME)
            .arg("--print")
            .arg("sysroot")
            .output()
            .expect("rustc --print sysroot should succeed");

        let stdout_string =
            String::from_utf8(output.stdout).expect("Can't parse rustc --print rustc stdout");

        PathBuf::from(stdout_string.trim()).join("bin/rustc")
    };

    // When executing the local command:
    // 1. Set the target directory to a subdirectory of the program's target directory to avoid
    //    build
    // conflicts with the parent process. Source: https://github.com/rust-lang/cargo/issues/6412
    // 2. Set the rustup toolchain to succinct.
    // 3. Set the encoded rust flags.
    // 4. Remove the rustc configuration, otherwise in a build script it will attempt to compile the
    //    program with the toolchain of the normal build process, rather than the Succinct
    //    toolchain.
    // 5. Remove all the environment variables related to cargo activated features and configuration
    //    options.
    command
        .current_dir(canonicalized_program_dir)
        .env("CARGO_ENCODED_RUSTFLAGS", get_rust_compiler_flags(args, &parsed_version))
        .env_remove("RUSTC")
        .env("RUSTC", rustc_bin.display().to_string())
        .env("CARGO_TARGET_DIR", program_metadata.target_directory.join(HELPER_TARGET_SUBDIR))
        // TODO: remove once trim-paths is supported - https://github.com/rust-lang/rust/issues/111540
        .env("RUSTC_BOOTSTRAP", "1") // allows trim-paths.
        .args(get_program_build_args(args));
    env::vars()
        .map(|v| v.0)
        .filter(|v| v.starts_with("CARGO_FEATURE_") || v.starts_with("CARGO_CFG_"))
        .fold(&mut command, Command::env_remove);
    command
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_embed_metadata_version_compatibility() {
        let rustc_100 = semver::Version::parse("1.100.1-dev").unwrap();
        let rustc_101 = semver::Version::parse("1.101.0-dev").unwrap();
        let cargo_101 = semver::Version::parse("1.101.0").unwrap();
        let cargo_103_nightly = semver::Version::parse("1.103.0-nightly").unwrap();

        assert!(needs_older_cargo_for_embed_metadata(&rustc_100, &cargo_103_nightly));
        assert!(!needs_older_cargo_for_embed_metadata(&rustc_100, &cargo_101));
        assert!(!needs_older_cargo_for_embed_metadata(&rustc_101, &cargo_103_nightly));
    }

    #[test]
    fn test_parse_tool_version() {
        assert_eq!(
            parse_tool_version("cargo 1.103.0-nightly (02e765c49 2026-12-25)\n"),
            Some(semver::Version::parse("1.103.0-nightly").unwrap())
        );
    }
}
