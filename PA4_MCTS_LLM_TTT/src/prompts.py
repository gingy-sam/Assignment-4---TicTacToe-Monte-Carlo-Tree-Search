from __future__ import annotations

from .tictactoe import State, pretty_board

SYSTEM_INSTRUCTIONS = (
    "You are a Tic-Tac-Toe position evaluator. "
    "You output ONLY valid JSON. No extra text."
)

def make_eval_prompt(state: State, root_player: str) -> str:
    """
    Ask for probability that root_player eventually wins from this position,
    assuming both sides play reasonably well.
    """
    board_txt = pretty_board(state.board)
    return f"""
Evaluate the Tic-Tac-Toe position.

Board (· = empty):
{board_txt}

Player to move now: {state.player_to_move}
Root player for evaluation: {root_player}

Return ONLY JSON with this schema:
{{"value": number}}

Where value is a win probability in [0,1] for the ROOT player (not the side to move).
Use 1.0 if ROOT is winning, 0.0 if ROOT is losing, 0.5 if drawish/unclear.
""".strip()
