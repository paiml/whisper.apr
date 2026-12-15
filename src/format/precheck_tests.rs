//! Tests for `precheck_apr_bytes` (#94).

use super::{create_test_apr, precheck_apr_bytes};

#[test]
fn valid_v2_fixture_passes() {
    assert!(precheck_apr_bytes(&create_test_apr()).is_ok());
}

#[test]
fn v1_is_refused_naming_version() {
    let err = precheck_apr_bytes(b"APR1\0\0\0\0\0\0\0\0")
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("incompatible") && err.contains("version 1"),
        "{err}"
    );
}

#[test]
fn corrupt_trailer_is_refused_as_checksum() {
    let mut data = create_test_apr();
    let last = data.len() - 5;
    data[last] ^= 0xFF;
    let err = precheck_apr_bytes(&data)
        .unwrap_err()
        .to_string()
        .to_lowercase();
    assert!(err.contains("checksum"), "{err}");
}

#[test]
fn non_apr_bytes_are_left_to_the_parser() {
    assert!(precheck_apr_bytes(b"XXXXnot an apr file at all").is_ok());
}
