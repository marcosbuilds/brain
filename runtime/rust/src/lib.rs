pub mod config;
pub mod effort;
pub mod events;
pub mod memory;
pub mod model;
pub mod provider;
pub mod session;
pub mod skills;

pub const RUNTIME_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const RUNTIME_ID: &str = "brain-runtime-rust-lab";
pub const LORAN_MODEL_ID: &str = "loran";
pub const LORAN_MODEL_STATUS: &str = "weights_not_present";

pub fn workspace_root() -> std::path::PathBuf {
    let brain_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    brain_root
        .parent()
        .and_then(std::path::Path::parent)
        .filter(|root| root.join("products").is_dir())
        .map(std::path::Path::to_path_buf)
        .unwrap_or(brain_root)
}

pub fn model_manifest() -> &'static str {
    include_str!("../model.json")
}
