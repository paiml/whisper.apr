//! Unit tests for `parakeet_apr_io` (`WAPR-TDT-001`).

#[cfg(not(feature = "std"))]
use alloc::{string::String, vec, vec::Vec};

use super::{
    fnv1a_32, read_parakeet_apr_bytes, write_parakeet_apr_bytes, PackedInt4Tensor,
    ParakeetAprBundle, ParakeetAprMetadata, INT4_GROUP_SIZE, PARAKEET_APR_MAGIC,
    PARAKEET_APR_VERSION,
};

fn resign_checksum(buf: &mut [u8]) {
    let split = buf.len() - 4;
    let sum = fnv1a_32(&buf[..split]);
    buf[split..].copy_from_slice(&sum.to_le_bytes());
}

fn sign_body(mut body: Vec<u8>) -> Vec<u8> {
    let sum = fnv1a_32(&body);
    body.extend_from_slice(&sum.to_le_bytes());
    body
}

fn push_str_raw(out: &mut Vec<u8>, text: &str) {
    out.extend_from_slice(&(text.len() as u32).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
}

fn sample_metadata(quant: &str, num_tensors: usize) -> ParakeetAprMetadata {
    ParakeetAprMetadata {
        arch: String::from("parakeet-tdt-0.6b-v3"),
        license: String::from("CC-BY-4.0"),
        attribution: String::from("NVIDIA NeMo Parakeet-TDT 0.6B v3"),
        quant: String::from(quant),
        num_tensors,
    }
}

fn sample_int4_tensor() -> PackedInt4Tensor {
    // 8 elements packed into 4 bytes (nibbles offset by +8: quant = nibble - 8).
    // Values: [0, 1, -2, 7, -7, 3, -4, 2] with scale 0.5 -> [0.0, 0.5, -1.0, 3.5, -3.5, 1.5, -2.0, 1.0].
    let nibbles: [u8; 8] = [8, 9, 6, 15, 1, 11, 4, 10];
    let data = vec![
        nibbles[0] | (nibbles[1] << 4),
        nibbles[2] | (nibbles[3] << 4),
        nibbles[4] | (nibbles[5] << 4),
        nibbles[6] | (nibbles[7] << 4),
    ];
    PackedInt4Tensor {
        shape: vec![1, 8],
        group_size: INT4_GROUP_SIZE,
        scales: vec![0.5_f32],
        data,
    }
}

fn sample_mixed_bundle() -> ParakeetAprBundle {
    ParakeetAprBundle {
        metadata: sample_metadata("int4_g32", 2),
        f32_tensors: vec![(
            String::from("parakeet.encoder.final_norm.weight"),
            vec![4],
            vec![1.25_f32, -4.5, 0.0, 7.75],
        )],
        int4_tensors: vec![(
            String::from("parakeet.encoder.pre_encode.w"),
            sample_int4_tensor(),
        )],
        vocab: Vec::new(),
    }
}

fn valid_header_prefix(num_tensors: u32) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(PARAKEET_APR_MAGIC);
    body.extend_from_slice(&PARAKEET_APR_VERSION.to_le_bytes());
    push_str_raw(&mut body, "parakeet-tdt-0.6b-v3");
    push_str_raw(&mut body, "CC-BY-4.0");
    push_str_raw(&mut body, "NVIDIA NeMo");
    push_str_raw(&mut body, "int4_g32");
    body.extend_from_slice(&num_tensors.to_le_bytes());
    body
}

#[test]
fn test_fnv1a_32_matches_ietf_reference_vectors() {
    assert_eq!(fnv1a_32(b""), 0x811c_9dc5);
    assert_eq!(fnv1a_32(b"a"), 0xe40c_292c);
    assert_eq!(fnv1a_32(b"foobar"), 0xbf9c_f968);
}

#[test]
fn test_roundtrip_mixed_f32_and_int4_bundle() {
    let bundle = sample_mixed_bundle();
    let apr_bytes = write_parakeet_apr_bytes(&bundle).expect("APR write should succeed");
    assert_eq!(&apr_bytes[..8], PARAKEET_APR_MAGIC);
    assert_eq!(
        u32::from_le_bytes([apr_bytes[8], apr_bytes[9], apr_bytes[10], apr_bytes[11]]),
        PARAKEET_APR_VERSION
    );

    let decoded = read_parakeet_apr_bytes(&apr_bytes).expect("APR read should succeed");
    assert_eq!(decoded, bundle);

    // Verify exact INT4 dequantization math after round-trip.
    let packed = &decoded.int4_tensors[0].1;
    let expected = [0.0_f32, 0.5, -1.0, 3.5, -3.5, 1.5, -2.0, 1.0];
    let mut restored = Vec::with_capacity(8);
    for (idx, &byte) in packed.data.iter().enumerate() {
        let lo = i8::try_from(byte & 0x0F).expect("nibble") - 8;
        let hi = i8::try_from(byte >> 4).expect("nibble") - 8;
        let scale = packed.scales[idx / (INT4_GROUP_SIZE / 2)];
        restored.push(f32::from(lo) * scale);
        restored.push(f32::from(hi) * scale);
    }
    assert_eq!(restored, expected);
}

#[test]
fn test_roundtrip_f32_only_bundle() {
    let bundle = ParakeetAprBundle {
        metadata: sample_metadata("fp16", 1),
        f32_tensors: vec![(
            String::from("parakeet.encoder.pre_encode.w"),
            vec![2, 2],
            vec![1.25_f32, -4.5, 0.0, 7.75],
        )],
        int4_tensors: Vec::new(),
        vocab: Vec::new(),
    };
    let apr_bytes = write_parakeet_apr_bytes(&bundle).expect("APR write should succeed");
    let decoded = read_parakeet_apr_bytes(&apr_bytes).expect("APR read should succeed");
    assert_eq!(decoded, bundle);
    assert!(decoded.int4_tensors.is_empty());
    assert_eq!(decoded.f32_tensors.len(), 1);
}

#[test]
fn test_fail_closed_bad_magic_version_checksum_and_truncation() {
    let valid = write_parakeet_apr_bytes(&sample_mixed_bundle()).expect("APR write should succeed");

    // Corrupted checksum
    let mut bad_crc = valid.clone();
    let last = bad_crc.len() - 1;
    bad_crc[last] ^= 0xFF;
    assert!(read_parakeet_apr_bytes(&bad_crc).is_err());

    // Bad magic with valid checksum
    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';
    resign_checksum(&mut bad_magic);
    assert!(read_parakeet_apr_bytes(&bad_magic).is_err());

    // Bad version with valid checksum
    let mut bad_ver = valid.clone();
    bad_ver[8..12].copy_from_slice(&99_u32.to_le_bytes());
    resign_checksum(&mut bad_ver);
    assert!(read_parakeet_apr_bytes(&bad_ver).is_err());

    // Truncated buffers
    assert!(read_parakeet_apr_bytes(&[]).is_err());
    assert!(read_parakeet_apr_bytes(&valid[..12]).is_err());
    assert!(read_parakeet_apr_bytes(&valid[..valid.len() - 5]).is_err());

    // Trailing garbage with valid checksum
    let mut extra = valid[..valid.len() - 4].to_vec();
    extra.extend_from_slice(&[0_u8; 5]);
    resign_checksum(&mut extra);
    assert!(read_parakeet_apr_bytes(&extra).is_err());
}

#[test]
fn test_fail_closed_missing_cc_by_4_license_and_provenance() {
    let bundle = sample_mixed_bundle();

    let mut bad_lic = bundle.clone();
    bad_lic.metadata.license = String::from("MIT");
    assert!(write_parakeet_apr_bytes(&bad_lic).is_err());

    let mut empty_arch = bundle.clone();
    empty_arch.metadata.arch = String::from("   ");
    assert!(write_parakeet_apr_bytes(&empty_arch).is_err());

    let mut empty_attr = bundle.clone();
    empty_attr.metadata.attribution = String::new();
    assert!(write_parakeet_apr_bytes(&empty_attr).is_err());

    let mut empty_quant = bundle.clone();
    empty_quant.metadata.quant = String::from("  ");
    assert!(write_parakeet_apr_bytes(&empty_quant).is_err());

    let mut bad_count = bundle.clone();
    bad_count.metadata.num_tensors = 99;
    assert!(write_parakeet_apr_bytes(&bad_count).is_err());

    // Reader refuses tampered license even with valid checksum
    let mut tampered = write_parakeet_apr_bytes(&bundle).expect("valid write");
    let pos = tampered
        .windows(9)
        .position(|win| win == b"CC-BY-4.0")
        .expect("license string must exist in payload");
    tampered[pos..pos + 9].copy_from_slice(b"MIT-00000");
    resign_checksum(&mut tampered);
    assert!(read_parakeet_apr_bytes(&tampered).is_err());
}

#[test]
fn test_fail_closed_non_finite_and_malformed_tensors() {
    let base = sample_mixed_bundle();

    // NaN / Inf in f32 tensor
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bad = base.clone();
        bad.f32_tensors[0].2[0] = bad_val;
        assert!(write_parakeet_apr_bytes(&bad).is_err());
    }

    // NaN / Inf / negative scale in int4 tensor
    for bad_scale in [f32::NAN, f32::INFINITY, -0.5_f32] {
        let mut bad = base.clone();
        bad.int4_tensors[0].1.scales[0] = bad_scale;
        assert!(write_parakeet_apr_bytes(&bad).is_err());
    }

    // Shape/value mismatch & bad group_size & empty name
    let mut bad_shape = base.clone();
    bad_shape.f32_tensors[0].1 = vec![5];
    assert!(write_parakeet_apr_bytes(&bad_shape).is_err());

    let mut bad_group = base.clone();
    bad_group.int4_tensors[0].1.group_size = 16;
    assert!(write_parakeet_apr_bytes(&bad_group).is_err());

    let mut bad_name = base.clone();
    bad_name.f32_tensors[0].0 = String::from("  ");
    assert!(write_parakeet_apr_bytes(&bad_name).is_err());

    // Reader rejects NaN injected directly into serialized f32 payload (re-signed)
    let mut raw_nan = write_parakeet_apr_bytes(&base).expect("valid write");
    let needle = 1.25_f32.to_le_bytes();
    let pos = raw_nan
        .windows(4)
        .position(|win| win == needle)
        .expect("1.25_f32 must appear in payload");
    raw_nan[pos..pos + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    resign_checksum(&mut raw_nan);
    assert!(read_parakeet_apr_bytes(&raw_nan).is_err());
}

#[test]
fn test_fail_closed_oom_dos_and_overflow_headers() {
    // 1. Crafted header with u32::MAX string length for `arch`
    let mut huge_str = Vec::new();
    huge_str.extend_from_slice(PARAKEET_APR_MAGIC);
    huge_str.extend_from_slice(&PARAKEET_APR_VERSION.to_le_bytes());
    huge_str.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(read_parakeet_apr_bytes(&sign_body(huge_str)).is_err());

    // 2. Crafted header with u32::MAX f32 tensor list count
    let mut huge_list = valid_header_prefix(u32::MAX);
    huge_list.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(read_parakeet_apr_bytes(&sign_body(huge_list)).is_err());

    // 3. Crafted header with u32::MAX shape rank inside f32 entry (padded past MIN_F32_ENTRY_BYTES)
    let mut huge_rank = valid_header_prefix(1);
    huge_rank.extend_from_slice(&1_u32.to_le_bytes()); // 1 f32 entry
    push_str_raw(&mut huge_rank, "w");
    huge_rank.extend_from_slice(&u32::MAX.to_le_bytes()); // rank = u32::MAX
    huge_rank.extend_from_slice(&[0_u8; 32]);
    assert!(read_parakeet_apr_bytes(&sign_body(huge_rank)).is_err());

    // 4. Crafted header with shape dimensions overflowing usize product (2^40 * 2^40 > 2^64)
    let mut shape_ovf = valid_header_prefix(1);
    shape_ovf.extend_from_slice(&1_u32.to_le_bytes()); // 1 f32 entry
    push_str_raw(&mut shape_ovf, "w");
    shape_ovf.extend_from_slice(&2_u32.to_le_bytes()); // rank = 2
    shape_ovf.extend_from_slice(&(1_u64 << 40).to_le_bytes());
    shape_ovf.extend_from_slice(&(1_u64 << 40).to_le_bytes());
    shape_ovf.extend_from_slice(&0_u32.to_le_bytes()); // 0 values
    shape_ovf.extend_from_slice(&0_u32.to_le_bytes()); // 0 int4 entries
    assert!(read_parakeet_apr_bytes(&sign_body(shape_ovf)).is_err());

    // 5. Invalid UTF-8 in arch string (re-signed)
    let mut bad_utf8 = Vec::new();
    bad_utf8.extend_from_slice(PARAKEET_APR_MAGIC);
    bad_utf8.extend_from_slice(&PARAKEET_APR_VERSION.to_le_bytes());
    bad_utf8.extend_from_slice(&2_u32.to_le_bytes());
    bad_utf8.extend_from_slice(&[0xFF, 0xFE]);
    assert!(read_parakeet_apr_bytes(&sign_body(bad_utf8)).is_err());
}

#[test]
fn roundtrip_minimal_34_byte_int4_entry() {
    let tiny_int4 = PackedInt4Tensor {
        shape: vec![1],
        group_size: INT4_GROUP_SIZE,
        scales: vec![0.5],
        data: vec![0x01],
    };
    let bundle = ParakeetAprBundle {
        metadata: ParakeetAprMetadata {
            arch: String::from("parakeet-tdt-0.6b-v3"),
            license: String::from("CC-BY-4.0"),
            attribution: String::from("test-attribution"),
            quant: String::from("int4_g32"),
            num_tensors: 1,
        },
        f32_tensors: Vec::new(),
        int4_tensors: vec![(String::from("w"), tiny_int4)],
        vocab: Vec::new(),
    };
    let bytes = write_parakeet_apr_bytes(&bundle).expect("write minimal 34-byte int4 entry");
    let decoded = read_parakeet_apr_bytes(&bytes).expect("read minimal 34-byte int4 entry");
    assert_eq!(decoded, bundle);
}

#[test]
fn roundtrip_v2_bundle_with_embedded_vocab() {
    let mut bundle = sample_mixed_bundle();
    bundle.vocab = vec![
        String::from("<unk>"),
        String::from("\u{2581}hello"),
        String::from("\u{2581}world."),
    ];
    let bytes = write_parakeet_apr_bytes(&bundle).expect("write v2 bundle");
    assert_eq!(
        u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
        super::PARAKEET_APR_VERSION_V2
    );
    let decoded = read_parakeet_apr_bytes(&bytes).expect("read v2 bundle");
    assert_eq!(decoded, bundle);
}
