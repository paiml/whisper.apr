//! Vocabulary loading and GPT-2 byte decoding for Whisper and Moonshine models.

use std::collections::HashMap;
use std::path::Path;

use crate::tokenizer::{special_tokens, Vocabulary};

use super::{ModelLoaderError, ModelLoaderResult};

/// 99 Whisper multilingual language codes (token IDs 50259–50357).
const WHISPER_LANGUAGES: &[&str] = &[
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it",
    "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur",
    "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
    "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si",
    "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
    "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln",
    "ha", "ba", "jw", "su",
];

/// Load Moonshine vocabulary from HuggingFace `tokenizer.json`.
pub(super) fn load_moonshine_vocabulary(
    tokenizer_path: &Path,
    verbose: bool,
) -> ModelLoaderResult<Vocabulary> {
    let json_str = crate::cli::fs_io::read_to_string(tokenizer_path)?;
    let json: serde_json::Value =
        serde_json::from_str(&json_str).map_err(|e| ModelLoaderError::Download(e.to_string()))?;

    let vocab_obj = json
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(|v| v.as_object())
        .ok_or_else(|| {
            ModelLoaderError::Download("Missing model.vocab in tokenizer.json".into())
        })?;

    let mut id_to_piece: HashMap<u32, String> = HashMap::new();
    for (piece, id_val) in vocab_obj {
        if let Some(id) = id_val.as_u64() {
            id_to_piece.insert(id as u32, piece.clone());
        }
    }

    if let Some(added) = json.get("added_tokens").and_then(|a| a.as_array()) {
        for token in added {
            if let (Some(id), Some(content)) = (
                token.get("id").and_then(|i| i.as_u64()),
                token.get("content").and_then(|c| c.as_str()),
            ) {
                id_to_piece
                    .entry(id as u32)
                    .or_insert_with(|| content.to_string());
            }
        }
    }

    let max_id = id_to_piece.keys().copied().max().unwrap_or(0);
    if verbose {
        eprintln!(
            "[INFO] Parsed tokenizer.json: {} vocab entries, max_id={}",
            id_to_piece.len(),
            max_id
        );
    }

    let mut vocab = Vocabulary::new();
    for id in 0..=max_id {
        let piece = id_to_piece.get(&id).cloned().unwrap_or_default();
        let assigned = vocab.add_token(piece.into_bytes());
        debug_assert_eq!(assigned, id);
    }

    Ok(vocab)
}

/// Append Whisper multilingual special tokens (SOT, languages, task tokens, and
/// 1,501 timestamp tokens) to `vocab`.
fn append_whisper_special_tokens(vocab: &mut Vocabulary, verbose: bool) {
    let current_size = vocab.len();

    while vocab.len() < special_tokens::SOT as usize {
        vocab.add_token(vec![0]);
    }

    vocab.add_token(b"<|startoftranscript|>".to_vec());

    for lang in WHISPER_LANGUAGES {
        vocab.add_token(format!("<|{lang}|>").into_bytes());
    }

    vocab.add_token(b"<|translate|>".to_vec());
    vocab.add_token(b"<|transcribe|>".to_vec());
    vocab.add_token(b"<|startoflm|>".to_vec());
    vocab.add_token(b"<|startofprev|>".to_vec());
    vocab.add_token(b"<|nospeech|>".to_vec());
    vocab.add_token(b"<|notimestamps|>".to_vec());

    for i in 0..1501 {
        let seconds = i as f32 * 0.02;
        vocab.add_token(format!("<|{seconds:.2}|>").into_bytes());
    }

    if verbose {
        eprintln!(
            "[INFO] Added {} special tokens (total: {})",
            vocab.len() - current_size,
            vocab.len()
        );
    }
}

/// Load vocabulary from HuggingFace `vocab.json` and append Whisper special tokens.
pub(super) fn load_vocabulary_from_json(
    vocab_path: &Path,
    verbose: bool,
) -> ModelLoaderResult<Vocabulary> {
    let vocab_json = crate::cli::fs_io::read_to_string(vocab_path)?;
    let token_map: HashMap<String, u32> =
        serde_json::from_str(&vocab_json).map_err(|e| ModelLoaderError::Download(e.to_string()))?;

    if verbose {
        eprintln!("[INFO] Loaded vocab.json with {} tokens", token_map.len());
    }

    let mut tokens: Vec<(String, u32)> = token_map.into_iter().collect();
    tokens.sort_by_key(|(_, id)| *id);

    let byte_decoder = build_gpt2_byte_decoder();
    let mut vocab = Vocabulary::new();

    for (token_str, expected_id) in tokens {
        let bytes = decode_gpt2_token(&token_str, &byte_decoder);
        let actual_id = vocab.add_token(bytes);

        if actual_id != expected_id && verbose {
            eprintln!(
                "[WARN] Token ID mismatch for '{}': expected {}, got {}",
                token_str, expected_id, actual_id
            );
        }
    }

    append_whisper_special_tokens(&mut vocab, verbose);
    Ok(vocab)
}

/// Build the GPT-2 byte decoder mapping (Unicode char -> byte value).
fn build_gpt2_byte_decoder() -> HashMap<char, u8> {
    let mut decoder = HashMap::new();
    let mut n = 0u32;

    for b in b'!'..=b'~' {
        decoder.insert(char::from(b), b);
    }
    for b in 0xa1u8..=0xac {
        decoder.insert(char::from(b), b);
    }
    for b in 0xaeu8..=0xff {
        decoder.insert(char::from(b), b);
    }

    for b in 0u8..=255 {
        if !decoder.values().any(|&v| v == b) {
            let unicode_char = char::from_u32(256 + n).unwrap_or('?');
            decoder.insert(unicode_char, b);
            n += 1;
        }
    }

    decoder
}

/// Decode a GPT-2 style token string to bytes.
fn decode_gpt2_token(token: &str, decoder: &HashMap<char, u8>) -> Vec<u8> {
    token
        .chars()
        .filter_map(|c| decoder.get(&c).copied())
        .collect()
}
