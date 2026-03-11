from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
import chess

from chessbot import predict_move


app = FastAPI()
templates = Jinja2Templates(directory="templates")
board = chess.Board()

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/fen")
def get_fen():
    return {"fen": board.fen()}


@app.get("/move/{move}")
def make_move(move: str):
    global board

    try:
        player_move = chess.Move.from_uci(move)

        if player_move not in board.legal_moves:
            return JSONResponse({"error": "invalid move"}, status_code=400)

        # player move
        board.push(player_move)

        # if game ended after player move
        if board.is_game_over():
            return {
                "fen": board.fen(),
                "bot_move": None,
                "game_over": True,
                "result": board.result()
            }

        # bot move
        bot_move = predict_move(board)
        if bot_move is not None:
            board.push(bot_move)

        return {
            "fen": board.fen(),
            "bot_move": bot_move.uci() if bot_move else None,
            "game_over": board.is_game_over(),
            "result": board.result() if board.is_game_over() else None
        }

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)