use super::*;

#[test]
fn test_get_cache_dir() {
    let cache_dir = get_cache_dir();
    let path_str = cache_dir.to_string_lossy();
    assert!(
        path_str.contains("whisper-apr"),
        "Cache dir should contain whisper-apr: {}",
        path_str
    );
}

#[test]
fn test_get_model_cache_path() {
    let path = get_model_cache_path(ModelSize::Tiny);
    assert!(path.ends_with("tiny.apr"), "Path should end with tiny.apr");
}

#[test]
fn test_get_hf_repo_id() {
    assert_eq!(get_hf_repo_id(ModelSize::Tiny), "openai/whisper-tiny");
    assert_eq!(get_hf_repo_id(ModelSize::Base), "openai/whisper-base");
    assert_eq!(get_hf_repo_id(ModelSize::Small), "openai/whisper-small");
    assert_eq!(get_hf_repo_id(ModelSize::Large), "openai/whisper-large-v3");
    assert_eq!(
        get_hf_repo_id(ModelSize::LargeV3Turbo),
        "openai/whisper-large-v3-turbo"
    );
    assert_eq!(
        get_hf_repo_id(ModelSize::MoonshineTiny),
        "usefulsensors/moonshine-tiny"
    );
    assert_eq!(
        get_hf_repo_id(ModelSize::MoonshineBase),
        "usefulsensors/moonshine-base"
    );
}

#[test]
fn test_get_model_filename() {
    assert_eq!(get_model_filename(ModelSize::Tiny), "tiny.apr");
    assert_eq!(get_model_filename(ModelSize::Small), "small.apr");
    assert_eq!(get_model_filename(ModelSize::Medium), "medium.apr");
    assert_eq!(
        get_model_filename(ModelSize::LargeV3Turbo),
        "large-v3-turbo.apr"
    );
    assert_eq!(
        get_model_filename(ModelSize::MoonshineTiny),
        "moonshine-tiny.apr"
    );
    assert_eq!(
        get_model_filename(ModelSize::MoonshineBase),
        "moonshine-base.apr"
    );
}

#[test]
fn test_gguf_magic_constant() {
    // "GGUF" in little-endian bytes
    let bytes = b"GGUF";
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    assert_eq!(magic, GGUF_MAGIC);
}

#[test]
fn test_moonshine_cache_paths() {
    let tiny_path = get_model_cache_path(ModelSize::MoonshineTiny);
    assert!(
        tiny_path.ends_with("moonshine-tiny.apr"),
        "Path should end with moonshine-tiny.apr: {}",
        tiny_path.display()
    );
    let base_path = get_model_cache_path(ModelSize::MoonshineBase);
    assert!(
        base_path.ends_with("moonshine-base.apr"),
        "Path should end with moonshine-base.apr: {}",
        base_path.display()
    );
}

#[test]
fn load_model_from_path_directory_names_path() {
    let dir =
        std::env::temp_dir().join(format!("whisper_apr_model_dir_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let err = load_model_from_path(&dir).expect_err("directory must fail model load");
    let _ = std::fs::remove_dir(&dir);
    let msg = err.to_string();
    assert!(
        msg.contains(&dir.display().to_string()),
        "expected error to name directory path, got: {msg}"
    );
    assert!(
        msg.contains("is a directory"),
        "expected error to explain directory rejection, got: {msg}"
    );
}
