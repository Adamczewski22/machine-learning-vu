import numpy as np
import chess

PIECE_IDXS = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
    chess.KING: 5,
}


def en_passant_exists(board: chess.Board) -> bool:
    if board.ep_square is None:
        return False
    return any(board.is_en_passant(m) for m in board.legal_moves)


def board_to_tensor(board: chess.Board, elo: int = 1800) -> np.ndarray:
    """Encodes the board and all required information within a 3-tensor"""
    C = 16
    tensor = np.zeros((C, 8, 8), dtype=np.uint8)

    # Add a plane for each piece
    for square, piece in board.piece_map().items():
        # Get coordinates
        file = chess.square_file(square)
        rank = chess.square_rank(square)
        row = 7 - rank
        col = file
        
        # Set position in the corresponding plane
        piece_idx = PIECE_IDXS[piece.piece_type]
        if piece.color == chess.BLACK:
            piece_idx += 6
            
        tensor[piece_idx, row, col] = 1
    
    # Add kingside castle rights plane
    kingside_castle_rights = board.has_kingside_castling_rights(board.turn)
    if kingside_castle_rights:
        tensor[12] = 1
    
    # Add queenside castle rights plane
    queenside_castle_rights = board.has_queenside_castling_rights(board.turn)
    if queenside_castle_rights:
        tensor[13] = 1

    # Add en passant rights plane
    en_passant_rights = en_passant_exists(board)
    if en_passant_rights:
        tensor[14] = 1

    # Add a plane which determines whose turn it is
    white_turn = board.turn == chess.WHITE
    if white_turn:
        tensor[15] = 1

    """
    # Add ELO 
    scaled_elo = int(elo / 12.0) # Scale ELO to fit within uint8 (0-255)
    scaled_elo = max(0, min(255, scaled_elo))
    tensor[16] = scaled_elo"""

    return tensor


def move_from_idx(idx: int) -> chess.Move:
    """Translates move index (0-4095) to the chess.Move object"""
    start_idx = idx // 64
    end_idx = idx % 64
    print(idx)
    print(start_idx, end_idx)
    return chess.Move(start_idx, end_idx)

def move_to_index(move: chess.Move) -> int:
    return 64 * move.from_square + move.to_square