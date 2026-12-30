use super::{Aligned, L1_SIZE, simd};
use crate::{
    board::Board,
    lookup::{attacks, pawn_pairs},
    nnue::Parameters,
    types::{ArrayVec, Bitboard, Color, Piece, PieceType, Square},
};

mod pawn_pair;
pub use pawn_pair::*;

#[cfg(not(target_feature = "avx2"))]
mod scalar;
#[cfg(not(target_feature = "avx2"))]
pub use scalar::*;
#[cfg(target_feature = "avx2")]
mod vectorized;
#[cfg(target_feature = "avx2")]
pub use vectorized::*;

#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct ThreatDelta(u32);

impl ThreatDelta {
    pub const fn new(piece: Piece, from: Square, attacked: Piece, to: Square, add: bool) -> Self {
        Self(
            piece as u32
                | ((from as u32) << 8)
                | ((attacked as u32) << 16)
                | ((to as u32) << 24)
                | ((add as u32) << 31),
        )
    }

    pub const fn piece(self) -> Piece {
        unsafe { std::mem::transmute(self.0 as u8) }
    }

    pub const fn from(self) -> Square {
        unsafe { std::mem::transmute((self.0 >> 8) as u8) }
    }

    pub const fn attacked(self) -> Piece {
        unsafe { std::mem::transmute((self.0 >> 16) as u8) }
    }

    pub const fn to(self) -> Square {
        unsafe { std::mem::transmute(((self.0 >> 24) & 0x7F) as u8) }
    }

    pub const fn add(self) -> bool {
        self.0 >> 31 != 0
    }
}

#[derive(Clone)]
pub struct ThreatAccumulator {
    pub values: Aligned<[[i16; L1_SIZE]; 2]>,
    /// A move changes at most 125 relations, and AVX-512 stores 16 of them at a time.
    pub delta: ArrayVec<ThreatDelta, 144>,
    pub accurate: [bool; 2],
}

impl ThreatAccumulator {
    pub const fn new() -> Self {
        Self {
            values: Aligned::new([[0; L1_SIZE]; 2]),
            delta: ArrayVec::new(),
            accurate: [false; 2],
        }
    }

    pub fn refresh(&mut self, board: &Board, pov: Color, parameters: &Parameters) {
        let view = relation_view(board.king_square(pov), pov);
        let pawns = board.pieces(PieceType::Pawn);

        let mut adds = ArrayVec::<usize, 8196>::new();

        for square in board.occupancies() {
            let piece = board.piece_on(square);
            let mut related = attacks(piece, square, board.occupancies()) & board.occupancies();

            if piece.piece_type() == PieceType::Pawn {
                let later = Bitboard(u64::MAX << square as u8);
                related = related & !pawns | pawn_pairs(square) & pawns & later;
            }

            for target in related {
                if let Some(row) = parameters.relation_row(piece, square, board.piece_on(target), target) {
                    adds.push(row ^ view);
                }
            }
        }

        unsafe {
            apply_rows(&Aligned::new([0; L1_SIZE]), &mut self.values[pov], adds.iter().as_slice(), &[], parameters)
        };

        self.accurate[pov] = true;
    }

    pub unsafe fn update(&mut self, prev: &Self, king: Square, pov: Color, parameters: &Parameters) {
        let mut adds = ArrayVec::<usize, 256>::new();
        let mut subs = ArrayVec::<usize, 256>::new();
        let view = relation_view(king, pov);

        for &td in self.delta.iter() {
            if let Some(row) = parameters.relation_row(td.piece(), td.from(), td.attacked(), td.to()) {
                if td.add() {
                    adds.push(row ^ view);
                } else {
                    subs.push(row ^ view);
                }
            }
        }

        apply_rows(
            &prev.values[pov],
            &mut self.values[pov],
            adds.iter().as_slice(),
            subs.iter().as_slice(),
            parameters,
        );

        self.accurate[pov] = true;
    }
}

/// The rows of a relation from the four views are neighbors, so a change of view flips the low bits of the row.
fn relation_view(king: Square, pov: Color) -> usize {
    2 * pov as usize + king.is_kingside() as usize
}

#[cfg(target_feature = "avx512f")]
const REGISTERS: usize = 16;
#[cfg(not(target_feature = "avx512f"))]
const REGISTERS: usize = 8;

unsafe fn apply_rows(
    input: &[i16; L1_SIZE], output: &mut [i16; L1_SIZE], adds: &[usize], subs: &[usize], parameters: &Parameters,
) {
    for offset in (0..L1_SIZE).step_by(REGISTERS * simd::I16_LANES) {
        let mut registers: [_; REGISTERS] =
            std::array::from_fn(|i| *input.as_ptr().add(offset + i * simd::I16_LANES).cast());

        for &row in adds {
            let weights = parameters.ft_relation_weights[row].as_ptr().add(offset);

            for (i, register) in registers.iter_mut().enumerate() {
                let weights = simd::convert_i8_i16(*weights.add(i * simd::I16_LANES).cast());
                *register = simd::add_i16(*register, weights);
            }
        }

        for &row in subs {
            let weights = parameters.ft_relation_weights[row].as_ptr().add(offset);

            for (i, register) in registers.iter_mut().enumerate() {
                let weights = simd::convert_i8_i16(*weights.add(i * simd::I16_LANES).cast());
                *register = simd::sub_i16(*register, weights);
            }
        }

        for (i, register) in registers.into_iter().enumerate() {
            *output.as_mut_ptr().add(offset + i * simd::I16_LANES).cast() = register;
        }
    }
}
