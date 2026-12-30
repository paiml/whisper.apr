//! Tests for the table-driven `crc32`.

use super::crc32;

#[test]
fn test_crc32_known_vector() {
    // Canonical IEEE CRC32 check value for the ASCII string "123456789".
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
}

#[test]
fn test_crc32_empty() {
    assert_eq!(crc32(b""), 0);
}

#[test]
fn test_crc32_matches_reference_bitwise() {
    // Cross-check the table-driven impl against the textbook bitwise one
    // over varied byte patterns, guarding against table-build regressions.
    fn bitwise(data: &[u8]) -> u32 {
        let mut crc: u32 = 0xFFFF_FFFF;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }
    for len in (0usize..=33).chain([63, 64, 65, 255, 1024, 4097]) {
        let data: Vec<u8> = (0..len).map(|i| (i * 31 + 7) as u8).collect();
        assert_eq!(crc32(&data), bitwise(&data), "mismatch at len {len}");
    }
}

#[test]
fn test_crc32_unaligned_slices() {
    let buf: Vec<u8> = (0..128usize)
        .map(|i| ((i * 53 + 11) & 0xFF) as u8)
        .collect();
    for offset in 0..8 {
        let slice = &buf[offset..];
        let copy = slice.to_vec();
        assert_eq!(
            crc32(slice),
            crc32(&copy),
            "unaligned slice mismatch at offset {offset}"
        );
    }
}
