from tensorflow import sigmoid
from tensorflow.keras.models import load_model
import tensorflow as tf
import numpy as np
import torch
import chess

from utils import board_to_tensor, move_to_index
from models.chess_bot_eg import Model

MODEL_VERSION = 2

#model = load_model(f"models/chess_bot_v{MODEL_VERSION}.keras")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Model()
model.load_state_dict(torch.load("models/weights_eg.pth", map_location=device))
model.eval()


def predict_move(board: chess.Board) -> chess.Move:
    # x = board_to_tensor(board) # keras
    x = torch.from_numpy(board_to_tensor(board)).float().unsqueeze(0).to(device)
    # x = np.transpose(x, (1, 2, 0)) # keras
    # x = np.expand_dims(x, axis=0) # keras

    x = torch.tensor(x, device=device)

    with torch.no_grad():
        logits = model(x)[0].cpu().numpy() 

    # logits = model.predict(x, verbose=0)[0] # keras

    best_move = None
    best_score = -np.inf

    for move in board.legal_moves:
        idx = move_to_index(move)
        score = logits[idx]
        if score > best_score:
            best_score = score
            best_move = move

    return best_move


test_positions = {
    # Openings
    "Start": chess.Board(),
    "After 1.e4": chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"),
    "After 1.d4": chess.Board("rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1"),
    "After 1.e4 e5 2.Nf3 Nc6 3.Bc4": chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 2 3"),
    "Sicilian after 1.e4 c5 2.Nf3": chess.Board("rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"),
    "Queen's Gambit after 1.d4 d5 2.c4": chess.Board("rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR b KQkq - 0 2"),

    # Early middlegame
    "Ruy Lopez": chess.Board("r1bqk1nr/pppp1ppp/2n5/1Bb1p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 5"),
    "Italian middlegame": chess.Board("r1bq1rk1/ppp2ppp/2n2n2/3pp3/2BPP3/2P2N2/PP3PPP/RNBQ1RK1 w - - 0 8"),
    "Queen's Gambit Declined structure": chess.Board("rnbq1rk1/pp3ppp/4pn2/2pp4/3P4/2N1PN2/PP3PPP/R1BQKB1R w KQ - 0 7"),

    # Tactical / mixed
    "Simple tactical position": chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 2 3"),
    "Castled kings, active pieces": chess.Board("r2q1rk1/ppp2ppp/2npbn2/3Np3/2B1P3/2N5/PPP2PPP/R1BQ1RK1 b - - 0 9"),

    # Endgames
    "King and pawn endgame": chess.Board("8/8/8/3k4/3P4/8/4K3/8 w - - 0 1"),
    "Rook endgame": chess.Board("8/8/3k4/8/3K4/8/4R3/7r w - - 0 1"),
}


# Run this for tests
"""
for name, board in test_positions.items():
    print(name)
    print(board)
    print("Prediction:", predict_move(board))
    print()"""

# Simple test
# print(predict_move(chess.Board()))