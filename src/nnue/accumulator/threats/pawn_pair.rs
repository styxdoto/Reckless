use crate::{
    board::Board,
    lookup::pawn_pairs,
    nnue::accumulator::threats::{ThreatAccumulator, ThreatDelta},
    types::{Bitboard, Piece, PieceType, Square},
};

pub fn push_pawn_pairs(
    accum: &mut ThreatAccumulator, board: &Board, pawns: Bitboard, piece: Piece, square: Square, add: bool,
) {
    if piece.piece_type() != PieceType::Pawn {
        return;
    }

    for paired in pawn_pairs(square) & pawns {
        accum.delta.push(ThreatDelta::new(piece, square, board.piece_on(paired), paired, add));
    }
}
