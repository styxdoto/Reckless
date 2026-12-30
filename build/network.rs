use crate::relations::Relations;

const L1_SIZE: usize = 1024;
const L2_SIZE: usize = 16;
const L3_SIZE: usize = 32;
const INPUT_BUCKETS: usize = 16;
const OUTPUT_BUCKETS: usize = 8;

const RELATIONS: usize = 64368;

const PIECE_WEIGHTS: usize = 2 * L1_SIZE * INPUT_BUCKETS * 768;
const FT_BIASES: usize = 2 * L1_SIZE;
const RELATION_WEIGHTS: usize = L1_SIZE * RELATIONS;

const L1_WEIGHTS: usize = L1_SIZE * OUTPUT_BUCKETS * L2_SIZE;
const L1_BIASES: usize = 4 * OUTPUT_BUCKETS * L2_SIZE;
const L2_WEIGHTS: usize = 4 * 2 * L2_SIZE * OUTPUT_BUCKETS * L3_SIZE;
const L2_BIASES: usize = 4 * OUTPUT_BUCKETS * L3_SIZE;
const L3_WEIGHTS: usize = 4 * (L3_SIZE + 2 * L2_SIZE) * OUTPUT_BUCKETS;
const L3_BIASES: usize = 4 * OUTPUT_BUCKETS;

const LAYERS: usize = L1_WEIGHTS + L1_BIASES + L2_WEIGHTS + L2_BIASES + L3_WEIGHTS + L3_BIASES;

/// Rearranges a trained network, with layers stored as `[input][bucket][output]`, into `nnue::Parameters`.
pub fn pack(network: &[u8]) -> Vec<u8> {
    let expected = PIECE_WEIGHTS + FT_BIASES + RELATION_WEIGHTS + LAYERS;
    assert!(network.len() == expected, "The network has {} bytes instead of {expected}", network.len());

    let (piece_weights, layers) = network.split_at(PIECE_WEIGHTS + FT_BIASES);
    let (relation_weights, layers) = layers.split_at(RELATION_WEIGHTS);
    let (l1_weights, layers) = layers.split_at(L1_WEIGHTS);
    let (l1_biases, layers) = layers.split_at(L1_BIASES);
    let (l2_weights, layers) = layers.split_at(L2_WEIGHTS);
    let (l2_biases, layers) = layers.split_at(L2_BIASES);
    let (l3_weights, l3_biases) = layers.split_at(L3_WEIGHTS);

    let relations = Relations::new();
    let mut packed = Vec::with_capacity(network.len());

    for row in relations.rows {
        packed.extend(&relation_weights[row * L1_SIZE..][..L1_SIZE]);
    }

    packed.extend(relations.lookup.into_iter().flat_map(u16::to_le_bytes));
    packed.extend(piece_weights);

    for bucket in 0..OUTPUT_BUCKETS {
        for group in l1_weights.as_chunks::<{ 4 * OUTPUT_BUCKETS * L2_SIZE }>().0 {
            for output in 0..L2_SIZE {
                for input in 0..4 {
                    packed.push(group[(input * OUTPUT_BUCKETS + bucket) * L2_SIZE + output]);
                }
            }
        }
    }

    packed.extend(l1_biases);
    packed.extend(group_by_bucket(l2_weights, 4 * L3_SIZE));
    packed.extend(l2_biases);
    packed.extend(group_by_bucket(l3_weights, 4));
    packed.extend(l3_biases);

    packed.resize(packed.len().next_multiple_of(4096), 0);
    packed
}

fn group_by_bucket(weights: &[u8], row_size: usize) -> Vec<u8> {
    (0..OUTPUT_BUCKETS)
        .flat_map(|bucket| weights.chunks_exact(row_size).skip(bucket).step_by(OUTPUT_BUCKETS))
        .flatten()
        .copied()
        .collect()
}
