use crate::nnue::{Aligned, L2_SIZE, L3_SIZE, Parameters};

/// Floating-point addition is not associative, so every target sums in the same four lanes to get the same result.
pub fn propagate_l3(
    l2_out: &Aligned<[f32; L3_SIZE]>, l1_out: &Aligned<[f32; 2 * L2_SIZE]>, bucket: usize, parameters: &Parameters,
) -> f32 {
    const LANES: usize = 4;

    let (l2_weights, l1_weights) = parameters.l3_weights[bucket].split_at(L3_SIZE);
    let mut sums = [0.0; LANES];

    for (weights, inputs) in [(l2_weights, l2_out.as_slice()), (l1_weights, l1_out.as_slice())] {
        for (weights, inputs) in weights.as_chunks::<LANES>().0.iter().zip(inputs.as_chunks::<LANES>().0) {
            for lane in 0..LANES {
                sums[lane] += weights[lane] * inputs[lane];
            }
        }
    }

    parameters.l3_biases[bucket] + ((sums[0] + sums[1]) + (sums[2] + sums[3]))
}
