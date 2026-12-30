//! Relations are the network inputs that depend on two pieces: threats, and pairs of nearby pawns.

use std::collections::HashMap;

use crate::maps;

/// The types of pieces that a piece of each type threatens, from pawn to queen.
const VICTIMS: [&[usize]; 5] = [&[1, 3], &[0, 1, 2, 3, 4], &[0, 1, 2, 3], &[0, 1, 2, 3], &[0, 1, 2, 3, 4]];

const PAWN_PAIRS: usize = 96 * 95 / 2;

pub struct Relations {
    /// Row of the trained network for every packed row.
    ///
    /// The four views of a relation are neighbors: bit 0 mirrors the board, bit 1 takes Black's point of view.
    pub rows: Vec<usize>,
    /// Packed row by `[piece][from][related][to]`, `u16::MAX` where the pieces are not related.
    ///
    /// Threats between pieces of the same type are listed once, from the lower square.
    pub lookup: Vec<u16>,
}

impl Relations {
    pub fn new() -> Self {
        let attacks = generate_attacks();
        let pawn_pairs = maps::generate_pawn_pair_map();

        let mut relations = Self { rows: Vec::new(), lookup: vec![u16::MAX; 12 * 64 * 12 * 64] };
        let mut packed = HashMap::new();

        for piece in 0..10 {
            for related in 0..10 {
                for from in 0..64 {
                    let is_pawn_pair = piece / 2 == 0 && related / 2 == 0;
                    let is_threat = VICTIMS[piece / 2].contains(&(related / 2));

                    let targets = match (is_pawn_pair, is_threat) {
                        (true, _) => pawn_pairs[from],
                        (_, true) => attacks[piece][from],
                        _ => 0,
                    };

                    for to in (0..64).filter(|to| targets & (1 << to) != 0) {
                        // Pieces of the same type threaten each other, which counts once.
                        if piece / 2 == related / 2 && !is_pawn_pair && from > to {
                            continue;
                        }

                        let views = [0, 1, 2, 3].map(|view| {
                            let (pov, flip) = (view / 2, (56 * (view / 2)) ^ (7 * (view % 2)));
                            let (piece, from) = (piece ^ pov, from ^ flip);
                            let (related, to) = (related ^ pov, to ^ flip);

                            match is_pawn_pair {
                                true => pawn_pair_index(piece, from, related, to),
                                false => PAWN_PAIRS + threat_index(&attacks, piece, from, related, to),
                            }
                        });

                        if !packed.contains_key(&views[0]) {
                            for row in views {
                                packed.entry(row).or_insert(relations.rows.len());
                                relations.rows.push(row);
                            }
                        }

                        let row = packed[&views[0]];
                        assert!((0..4).all(|view| relations.rows[row ^ view] == views[view]));

                        relations.lookup[((piece * 64 + from) * 12 + related) * 64 + to] = row as u16;
                    }
                }
            }
        }

        relations
    }
}

fn generate_attacks() -> [[u64; 64]; 10] {
    let [mut white_pawn, mut black_pawn] = maps::generate_pawn_map();
    for square in (0..8).chain(56..64) {
        white_pawn[square] = 0;
        black_pawn[square] = 0;
    }

    let knight = maps::generate_knight_map();
    let bishop = maps::generate_slider_map(&[9, 7, -7, -9]);
    let rook = maps::generate_slider_map(&[8, -8, 1, -1]);
    let queen = std::array::from_fn(|square| bishop[square] | rook[square]);

    [white_pawn, black_pawn, knight, knight, bishop, bishop, rook, rook, queen, queen]
}

/// Threats are ordered by the color and type of the attacker, the color and type of the victim, and the squares.
fn threat_index(
    attacks: &[[u64; 64]; 10], mut piece: usize, mut from: usize, mut victim: usize, mut to: usize,
) -> usize {
    if piece / 2 == victim / 2 && from < to {
        std::mem::swap(&mut piece, &mut victim);
        std::mem::swap(&mut from, &mut to);
    }

    let count = |squares: &[u64]| squares.iter().map(|attacks| attacks.count_ones() as usize).sum::<usize>();
    let size = |piece: usize| 2 * VICTIMS[piece / 2].len() * count(&attacks[piece]);

    let previous = [0, 2, 4, 6, 8, 1, 3, 5, 7, 9].into_iter().take_while(|&other| other != piece);
    let victims = VICTIMS[piece / 2];
    let slot = (victim % 2) * victims.len() + victims.iter().position(|&other| other == victim / 2).unwrap();

    previous.map(size).sum::<usize>()
        + slot * count(&attacks[piece])
        + count(&attacks[piece][..from])
        + (attacks[piece][from] & ((1 << to) - 1)).count_ones() as usize
}

/// Pawn pairs are unordered, so they form a triangular table over the 96 colored pawn squares.
fn pawn_pair_index(pawn: usize, square: usize, other: usize, other_square: usize) -> usize {
    let first = 48 * pawn + square - 8;
    let second = 48 * other + other_square - 8;

    let (low, high) = (first.min(second), first.max(second));
    high * (high - 1) / 2 + low
}
