//! Unit tests for `parakeet_safetensors`.

use super::{
    bf16_to_f32, convert_safetensors_buffer, extract_tensor_f32, f16_to_f32,
    parse_safetensors_header, ParakeetVocab, SafetensorDtype, SafetensorEntry,
};
use crate::format::parakeet_convert::{dequantize_group32_int4, ParakeetQuantMode};

fn build_safetensors(header_json: &str, payload: &[u8]) -> Vec<u8> {
    let hdr = header_json.as_bytes();
    let mut buf = Vec::with_capacity(8 + hdr.len() + payload.len());
    buf.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    buf.extend_from_slice(hdr);
    buf.extend_from_slice(payload);
    buf
}

#[test]
fn test_f16_and_bf16_bit_exact_reference_vectors() {
    // IEEE-754 binary16 bit-exact conversions:
    // +0.0, -0.0, 1.0, -2.0, min normal (2^-14), max normal (65504.0),
    // smallest subnormal (2^-24), largest subnormal ((1023/1024)*2^-14),
    // +Inf, -Inf, quiet NaN.
    assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
    assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    assert_eq!(f16_to_f32(0x3C00).to_bits(), 1.0f32.to_bits());
    assert_eq!(f16_to_f32(0xC000).to_bits(), (-2.0f32).to_bits());
    assert_eq!(f16_to_f32(0x0400).to_bits(), 2.0f32.powi(-14).to_bits());
    assert_eq!(f16_to_f32(0x7BFF).to_bits(), 65504.0f32.to_bits());
    assert_eq!(f16_to_f32(0x0001).to_bits(), 2.0f32.powi(-24).to_bits());
    assert_eq!(
        f16_to_f32(0x03FF).to_bits(),
        (1023.0f32 / 1024.0 * 2.0f32.powi(-14)).to_bits()
    );
    assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
    assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
    assert!(f16_to_f32(0x7E00).is_nan());

    // bfloat16 bit-exact conversions: +0.0, -0.0, 1.5, -3.0, +Inf, -Inf, NaN.
    assert_eq!(bf16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
    assert_eq!(bf16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    assert_eq!(bf16_to_f32(0x3FC0).to_bits(), 1.5f32.to_bits());
    assert_eq!(bf16_to_f32(0xC040).to_bits(), (-3.0f32).to_bits());
    assert_eq!(bf16_to_f32(0x7F80), f32::INFINITY);
    assert_eq!(bf16_to_f32(0xFF80), f32::NEG_INFINITY);
    assert!(bf16_to_f32(0x7FC0).is_nan());
}

#[test]
fn test_parse_and_extract_f32_f16_bf16_with_metadata() {
    let mut payload = Vec::new();
    for &v in &[1.5f32, -2.25f32] {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    // F16: 1.0 (0x3C00), -2.0 (0xC000), 0.0 (0x0000), smallest subnormal 2^-24 (0x0001)
    for &bits in &[0x3C00u16, 0xC000u16, 0x0000u16, 0x0001u16] {
        payload.extend_from_slice(&bits.to_le_bytes());
    }
    // BF16: 1.5 (0x3FC0), -3.0 (0xC040)
    for &bits in &[0x3FC0u16, 0xC040u16] {
        payload.extend_from_slice(&bits.to_le_bytes());
    }
    let header = r#"{"__metadata__":{"format":"pt","note":"a\"}{b"},"encoder.layers.0.w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"decoder.prediction.b":{"dtype":"F16","shape":[2,2],"data_offsets":[8,16]},"joint.out":{"dtype":"BF16","shape":[2],"data_offsets":[16,20]}}"#;
    let buf = build_safetensors(header, &payload);

    let (entries, data_base) = parse_safetensors_header(&buf).expect("valid header should parse");
    assert_eq!(data_base, 8 + header.len());
    assert_eq!(entries.len(), 3);
    assert_eq!(entries[0].dtype, SafetensorDtype::F32);
    assert_eq!(entries[1].dtype, SafetensorDtype::F16);
    assert_eq!(entries[2].dtype, SafetensorDtype::Bf16);

    let f32_vals = extract_tensor_f32(&buf, data_base, &entries[0]).expect("F32 extract");
    assert_eq!(f32_vals, vec![1.5, -2.25]);

    let f16_vals = extract_tensor_f32(&buf, data_base, &entries[1]).expect("F16 extract");
    assert_eq!(f16_vals[0].to_bits(), 1.0f32.to_bits());
    assert_eq!(f16_vals[1].to_bits(), (-2.0f32).to_bits());
    assert_eq!(f16_vals[2].to_bits(), 0.0f32.to_bits());
    assert_eq!(f16_vals[3].to_bits(), 2.0f32.powi(-24).to_bits());

    let bf16_vals = extract_tensor_f32(&buf, data_base, &entries[2]).expect("BF16 extract");
    assert_eq!(bf16_vals, vec![1.5, -3.0]);
}

#[test]
fn test_parse_refuses_malformed_overflow_and_out_of_bounds_buffers() {
    // Truncated / empty / u64::MAX header length overflow.
    assert!(parse_safetensors_header(&[0, 1, 2]).is_err());
    assert!(parse_safetensors_header(&0u64.to_le_bytes()).is_err());
    assert!(parse_safetensors_header(&u64::MAX.to_le_bytes()).is_err());

    let mut oversized_hdr = Vec::new();
    oversized_hdr.extend_from_slice(&100u64.to_le_bytes());
    oversized_hdr.extend_from_slice(b"{}");
    assert!(parse_safetensors_header(&oversized_hdr).is_err());

    // Invalid UTF-8 in header.
    let mut non_utf8 = Vec::new();
    non_utf8.extend_from_slice(&2u64.to_le_bytes());
    non_utf8.extend_from_slice(&[0xFF, 0xFE]);
    assert!(parse_safetensors_header(&non_utf8).is_err());

    // Trailing comma and duplicate keys in header.
    let trailing_comma = build_safetensors(
        r#"{"joint.w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},}"#,
        &[0u8; 4],
    );
    assert!(parse_safetensors_header(&trailing_comma).is_err());

    let dup_key = build_safetensors(
        r#"{"joint.w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"joint.w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        &[0u8; 4],
    );
    assert!(parse_safetensors_header(&dup_key).is_err());

    // Malformed array with empty element.
    let bad_array = build_safetensors(
        r#"{"joint.w":{"dtype":"F32","shape":[1,,1],"data_offsets":[0,4]}}"#,
        &[0u8; 4],
    );
    assert!(parse_safetensors_header(&bad_array).is_err());

    // OOB, inverted offsets, unsupported dtype, shape/span mismatch.
    let oob = build_safetensors(
        r#"{"joint.w":{"dtype":"F32","shape":[2],"data_offsets":[0,16]}}"#,
        &[0u8; 8],
    );
    assert!(parse_safetensors_header(&oob).is_err());

    let inverted = build_safetensors(
        r#"{"joint.w":{"dtype":"F32","shape":[1],"data_offsets":[8,4]}}"#,
        &[0u8; 8],
    );
    assert!(parse_safetensors_header(&inverted).is_err());

    let bad_dtype = build_safetensors(
        r#"{"joint.w":{"dtype":"I8","shape":[1],"data_offsets":[0,1]}}"#,
        &[0u8; 1],
    );
    assert!(parse_safetensors_header(&bad_dtype).is_err());

    let mismatch_entry = SafetensorEntry {
        name: String::from("joint.w"),
        dtype: SafetensorDtype::F32,
        shape: vec![3],
        data_start: 0,
        data_end: 8,
    };
    assert!(extract_tensor_f32(&[0u8; 16], 8, &mismatch_entry).is_err());

    let overflow_entry = SafetensorEntry {
        name: String::from("joint.w"),
        dtype: SafetensorDtype::F32,
        shape: vec![usize::MAX, 2],
        data_start: 0,
        data_end: 8,
    };
    assert!(extract_tensor_f32(&[0u8; 16], 8, &overflow_entry).is_err());
}

#[test]
fn test_extract_and_convert_refuse_nan_and_inf_tensors() {
    // F32 NaN
    let f32_nan = build_safetensors(
        r#"{"joint.w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        &f32::NAN.to_le_bytes(),
    );
    let (entries, base) = parse_safetensors_header(&f32_nan).expect("header valid");
    assert!(extract_tensor_f32(&f32_nan, base, &entries[0]).is_err());
    assert!(
        convert_safetensors_buffer(&f32_nan, ParakeetQuantMode::Fp32, "parakeet-tdt-0.6b-v3")
            .is_err()
    );

    // F16 +Inf (0x7C00)
    let f16_inf = build_safetensors(
        r#"{"joint.w":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}"#,
        &0x7C00u16.to_le_bytes(),
    );
    let (entries, base) = parse_safetensors_header(&f16_inf).expect("header valid");
    assert!(extract_tensor_f32(&f16_inf, base, &entries[0]).is_err());

    // BF16 NaN (0x7FC0)
    let bf16_nan = build_safetensors(
        r#"{"joint.w":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#,
        &0x7FC0u16.to_le_bytes(),
    );
    let (entries, base) = parse_safetensors_header(&bf16_nan).expect("header valid");
    assert!(extract_tensor_f32(&bf16_nan, base, &entries[0]).is_err());
}

#[test]
fn test_parakeet_vocab_sentencepiece_roundtrip_and_refusals() {
    let tsv = "<unk>\t0.0\n\u{2581}hello\t-1.2\n\u{2581}world\t-2.3\n!\t-3.4\n";
    let vocab = ParakeetVocab::from_vocab_tsv(tsv).expect("valid vocab TSV");
    assert_eq!(vocab.len(), 4);
    assert!(!vocab.is_empty());
    assert_eq!(vocab.token(0), Some("<unk>"));
    assert_eq!(vocab.token(1), Some("\u{2581}hello"));
    assert_eq!(vocab.token(99), None);
    assert_eq!(vocab.decode_ids(&[0, 1, 0, 2, 3, 0, 99], 0), "hello world!");
    assert_eq!(vocab.decode_ids(&[0, 0], 0), "");

    assert!(ParakeetVocab::from_vocab_tsv("").is_err());
    assert!(ParakeetVocab::from_vocab_tsv("\n\n").is_err());
    assert!(ParakeetVocab::from_vocab_tsv("\t-1.0\n").is_err());
}

#[test]
fn test_convert_safetensors_buffer_int4_fp32_and_refusals() {
    let weights = [0.0f32, 1.0, -2.0, 3.5];
    let mut payload = Vec::new();
    for &w in &weights {
        payload.extend_from_slice(&w.to_le_bytes());
    }
    let header = r#"{"encoder.pre_encode.w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
    let buf = build_safetensors(header, &payload);

    let int4_bundle =
        convert_safetensors_buffer(&buf, ParakeetQuantMode::Int4Group32, "parakeet-tdt-0.6b-v3")
            .expect("INT4 conversion should succeed");
    assert_eq!(int4_bundle.metadata.quant, "int4_group32");
    assert_eq!(int4_bundle.metadata.license, "CC-BY-4.0");
    assert_eq!(int4_bundle.metadata.num_tensors, 1);
    assert!(int4_bundle.f32_tensors.is_empty());
    assert_eq!(int4_bundle.int4_tensors.len(), 1);
    assert_eq!(
        int4_bundle.int4_tensors[0].0,
        "parakeet.encoder.pre_encode.w"
    );
    let restored =
        dequantize_group32_int4(&int4_bundle.int4_tensors[0].1).expect("dequantize INT4");
    // max_abs = 3.5 => scale = 0.5; all weights [0.0, 1.0, -2.0, 3.5] are exact multiples of 0.5!
    assert_eq!(restored, weights.to_vec());

    let fp32_bundle =
        convert_safetensors_buffer(&buf, ParakeetQuantMode::Fp32, "parakeet-tdt-0.6b-v3")
            .expect("FP32 conversion should succeed");
    assert_eq!(fp32_bundle.metadata.quant, "fp32");
    assert!(fp32_bundle.int4_tensors.is_empty());
    assert_eq!(fp32_bundle.f32_tensors.len(), 1);
    assert_eq!(
        fp32_bundle.f32_tensors[0].0,
        "parakeet.encoder.pre_encode.w"
    );
    assert_eq!(fp32_bundle.f32_tensors[0].1, vec![2, 2]);
    assert_eq!(fp32_bundle.f32_tensors[0].2, weights.to_vec());

    // Fail-closed: Fp16 and Int8 must be refused rather than mislabeling FP32 payloads.
    assert!(
        convert_safetensors_buffer(&buf, ParakeetQuantMode::Fp16, "parakeet-tdt-0.6b-v3").is_err()
    );
    assert!(
        convert_safetensors_buffer(&buf, ParakeetQuantMode::Int8, "parakeet-tdt-0.6b-v3").is_err()
    );

    let bad_key_buf = build_safetensors(
        r#"{"unknown.layer.weight":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#,
        &payload,
    );
    assert!(convert_safetensors_buffer(
        &bad_key_buf,
        ParakeetQuantMode::Fp32,
        "parakeet-tdt-0.6b-v3",
    )
    .is_err());
}

#[test]
fn test_json_string_unescaping_and_escape_duplicate_key_detection() {
    // Valid JSON escapes in tensor key & metadata value (including surrogate pair U+1F600).
    let valid_escapes = build_safetensors(
        r#"{"\u005f_metadata__":{"note":"\"\\\/\b\f\n\r\t\uD83D\uDE00"},"joint.\u0077":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        &[0u8; 4],
    );
    let (entries, _) =
        parse_safetensors_header(&valid_escapes).expect("valid RFC 8259 escapes should parse");
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].name, "joint.w");

    // Duplicate tensor key via \uXXXX escape bypass must be rejected.
    let esc_dup = build_safetensors(
        r#"{"joint.w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"joint.\u0077":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#,
        &[0u8; 8],
    );
    assert!(parse_safetensors_header(&esc_dup).is_err());

    // Duplicate __metadata__ (literal + literal, and literal + escaped) must be rejected.
    let dup_meta_lit = build_safetensors(
        r#"{"__metadata__":{"a":"1"},"__metadata__":{"b":"2"},"joint.w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        &[0u8; 4],
    );
    assert!(parse_safetensors_header(&dup_meta_lit).is_err());

    let dup_meta_esc = build_safetensors(
        r#"{"__metadata__":{"a":"1"},"\u005f_metadata__":{"b":"2"},"joint.w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        &[0u8; 4],
    );
    assert!(parse_safetensors_header(&dup_meta_esc).is_err());

    // Unescaped ASCII control characters (0x00..=0x1F) inside strings must be rejected.
    let ctrl_char = build_safetensors(
        "{\"__metadata__\":{\"a\":\"bad\x01char\"},\"joint.w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
        &[0u8; 4],
    );
    assert!(parse_safetensors_header(&ctrl_char).is_err());

    let raw_newline = build_safetensors(
        "{\"__metadata__\":{\"a\":\"bad\nline\"},\"joint.w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
        &[0u8; 4],
    );
    assert!(parse_safetensors_header(&raw_newline).is_err());

    // Invalid escapes and lone UTF-16 surrogates must be rejected.
    let bad_esc = build_safetensors(
        r#"{"__metadata__":{"a":"\x41"},"joint.w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        &[0u8; 4],
    );
    assert!(parse_safetensors_header(&bad_esc).is_err());

    let lone_high = build_safetensors(
        r#"{"__metadata__":{"a":"\uD83D"},"joint.w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        &[0u8; 4],
    );
    assert!(parse_safetensors_header(&lone_high).is_err());

    let lone_low = build_safetensors(
        r#"{"__metadata__":{"a":"\uDE00"},"joint.w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        &[0u8; 4],
    );
    assert!(parse_safetensors_header(&lone_low).is_err());
}

#[test]
fn test_metadata_validation_and_trailing_garbage_and_depth_limit() {
    // Malformed __metadata__ body must be rejected.
    let malformed_meta = build_safetensors(
        r#"{"__metadata__":{ @@@ [ : , },"joint.w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        &[0u8; 4],
    );
    assert!(parse_safetensors_header(&malformed_meta).is_err());

    // Non-string value in __metadata__ must be rejected.
    let non_str_meta = build_safetensors(
        r#"{"__metadata__":{"k":123},"joint.w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        &[0u8; 4],
    );
    assert!(parse_safetensors_header(&non_str_meta).is_err());

    // Duplicate key inside __metadata__ (via escape) must be rejected.
    let dup_inner_meta = build_safetensors(
        r#"{"__metadata__":{"a":"1","\u0061":"2"},"joint.w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        &[0u8; 4],
    );
    assert!(parse_safetensors_header(&dup_inner_meta).is_err());

    // Trailing non-whitespace garbage after root JSON object must be rejected.
    let trailing_garbage = build_safetensors(
        r#"{"joint.w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}} garbage"#,
        &[0u8; 4],
    );
    assert!(parse_safetensors_header(&trailing_garbage).is_err());

    let trailing_nbsp = build_safetensors(
        "{\"joint.w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}\u{00A0}",
        &[0u8; 4],
    );
    assert!(parse_safetensors_header(&trailing_nbsp).is_err());

    // Deeply nested JSON exceeding MAX_JSON_DEPTH (64) must be rejected.
    let mut deep = String::new();
    for _ in 0..65 {
        deep.push('{');
    }
    for _ in 0..65 {
        deep.push('}');
    }
    let deep_buf = build_safetensors(&deep, &[]);
    assert!(parse_safetensors_header(&deep_buf).is_err());
}

#[test]
fn test_strict_json_integers_whitespace_and_non_overlapping_offsets() {
    // Reject "+4", leading zero "04", "00", and non-ASCII whitespace (\u{00A0}).
    let plus_sign = build_safetensors(
        r#"{"joint.w":{"dtype":"F32","shape":[1],"data_offsets":[0,+4]}}"#,
        &[0u8; 4],
    );
    assert!(parse_safetensors_header(&plus_sign).is_err());

    let leading_zero = build_safetensors(
        r#"{"joint.w":{"dtype":"F32","shape":[01],"data_offsets":[0,04]}}"#,
        &[0u8; 4],
    );
    assert!(parse_safetensors_header(&leading_zero).is_err());

    let double_zero = build_safetensors(
        r#"{"joint.w":{"dtype":"F32","shape":[1],"data_offsets":[00,4]}}"#,
        &[0u8; 4],
    );
    assert!(parse_safetensors_header(&double_zero).is_err());

    let unicode_ws = build_safetensors(
        "\u{00A0}{\"joint.w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
        &[0u8; 4],
    );
    assert!(parse_safetensors_header(&unicode_ws).is_err());

    let unicode_ws_in_array = build_safetensors(
        "{\"joint.w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,\u{00A0}4]}}",
        &[0u8; 4],
    );
    assert!(parse_safetensors_header(&unicode_ws_in_array).is_err());

    // Overlapping data_offsets (partial overlap and identical range) must be rejected.
    let partial_overlap = build_safetensors(
        r#"{"joint.a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"joint.b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#,
        &[0u8; 12],
    );
    assert!(parse_safetensors_header(&partial_overlap).is_err());

    let identical_overlap = build_safetensors(
        r#"{"joint.a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"joint.b":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
        &[0u8; 8],
    );
    assert!(parse_safetensors_header(&identical_overlap).is_err());

    // Out-of-order non-overlapping spans [8, 16) then [0, 8) must be accepted.
    let unordered_disjoint = build_safetensors(
        r#"{"joint.b":{"dtype":"F32","shape":[2],"data_offsets":[8,16]},"joint.a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
        &[0u8; 16],
    );
    let (entries, _) = parse_safetensors_header(&unordered_disjoint)
        .expect("out-of-order disjoint spans should parse");
    assert_eq!(entries.len(), 2);
}

#[test]
fn test_vocab_tsv_rejects_blank_interior_lines_and_preserves_crlf() {
    // Valid CRLF with single trailing newline preserves exact token IDs.
    let crlf_tsv = "<unk>\t0.0\r\n\u{2581}hi\t-1.0\r\n";
    let vocab = ParakeetVocab::from_vocab_tsv(crlf_tsv).expect("valid CRLF vocab TSV");
    assert_eq!(vocab.len(), 2);
    assert_eq!(vocab.token(0), Some("<unk>"));
    assert_eq!(vocab.token(1), Some("\u{2581}hi"));

    // Blank interior line must be rejected (never silently shift token IDs).
    assert!(ParakeetVocab::from_vocab_tsv("<unk>\t0.0\n\n\u{2581}hi\t-1.0\n").is_err());
    assert!(ParakeetVocab::from_vocab_tsv("<unk>\t0.0\r\n\r\n\u{2581}hi\t-1.0\r\n").is_err());
    // Leading blank line and extra trailing blank line must also be rejected.
    assert!(ParakeetVocab::from_vocab_tsv("\n<unk>\t0.0\n").is_err());
    assert!(ParakeetVocab::from_vocab_tsv("<unk>\t0.0\n\n").is_err());
}

#[cfg(any(feature = "cli", feature = "converter"))]
#[test]
fn test_parakeet_vocab_from_hf_tokenizer_json() {
    let json = r#"{"model":{"type":"BPE","vocab":{"<unk>":0,"\u2581Hello":1,"\u2581world.":2}}}"#;
    let vocab = ParakeetVocab::from_hf_tokenizer_json(json).expect("parse hf tokenizer.json");
    assert_eq!(vocab.len(), 3);
    assert_eq!(vocab.decode_ids(&[1, 2, 3], 3), "Hello world.");

    let gap = r#"{"model":{"vocab":{"a":0,"b":2}}}"#;
    assert!(ParakeetVocab::from_hf_tokenizer_json(gap).is_err());
}
