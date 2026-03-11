from tensorflow import sigmoid
from tensorflow.keras.models import load_model
import tensorflow as tf
import numpy as np
import chess

model = load_model("models/chess_bot_v1.keras")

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


def board_to_tensor(board: chess.Board) -> np.ndarray:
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

    return tensor


def predict_move(board: chess.Board) -> chess.Move:
    best_move = None
    best_p_win = 0

    for move in board.legal_moves:
        next_board = board.copy()
        next_board.push(move)

        x = board_to_tensor(next_board)
        x = np.transpose(x, (1, 2, 0))   # (16, 8, 8) -> (8, 8, 16)
        x = np.expand_dims(x, axis=0)     # (8, 8, 16) -> (1, 8, 8, 16)

        p_loose = float(tf.sigmoid(model.predict(x)[0][0]).numpy())
        p_win = 1 - p_loose
        
        if p_win > best_p_win:
            best_move = move
            best_p_win = p_win

    return best_move
