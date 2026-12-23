//! The dense `forward` of a layer whose weights are quantized is an error.

use crate::model::LinearWeights;

#[test]
fn forward_on_quantized_weights_is_an_error_and_not_a_panic() {
    let mut layer = LinearWeights::new(2, 2);
    assert!(layer.forward(&[1.0, 2.0], 1).is_ok());

    layer.convert_to_f16();
    let error = layer.forward(&[1.0, 2.0], 1).expect_err("quantized");

    assert!(error.to_string().contains("forward_simd"), "{error}");
}
