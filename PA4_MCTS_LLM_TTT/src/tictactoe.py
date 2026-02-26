from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

Player = str  # "X" or "O"
Cell = str    # "X", "O", or " "
Board = Tuple[Cell, ...]  # length 9


WIN_LINES: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),  # cols
    (0, 4, 8), (2, 4, 6)              # diags
)


@dataclass(frozen=True)
class State:
    board: Board
    player_to_move: Player  # whose turn next


def initial_state() -> State:
    return State(board=(" ",) * 9, player_to_move="X")


def other_player(p: Player) -> Player:
    return "O" if p == "X" else "X"


def legal_moves(s: State) -> List[int]:
    return [i for i, c in enumerate(s.board) if c == " "]


def apply_move(s: State, move: int) -> State:
    if move < 0 or move > 8:
        raise ValueError(f"Move out of range: {move}")
    if s.board[move] != " ":
        raise ValueError(f"Illegal move {move}: cell occupied")
    b = list(s.board)
    b[move] = s.player_to_move
    return State(board=tuple(b), player_to_move=other_player(s.player_to_move))


def winner(s: State) -> Optional[Player]:
    b = s.board
    for a, c, d in WIN_LINES:
        if b[a] != " " and b[a] == b[c] == b[d]:
            return b[a]
    return None


def is_terminal(s: State) -> bool:
    return winner(s) is not None or all(c != " " for c in s.board)


def result_value_terminal(s: State, perspective: Player) -> float:
    """
    Only call on terminal states.
    Returns value in [0, 1]: win=1, draw=0.5, loss=0 from perspective player's viewpoint.
    """
    w = winner(s)
    if w is None:
        return 0.5
    return 1.0 if w == perspective else 0.0


def pretty_board(board: Board) -> str:
    def cell(c: str) -> str:
        return c if c != " " else "·"
    rows = [
        f"{cell(board[0])} {cell(board[1])} {cell(board[2])}",
        f"{cell(board[3])} {cell(board[4])} {cell(board[5])}",
        f"{cell(board[6])} {cell(board[7])} {cell(board[8])}",
    ]
    return "\n".join(rows)


def state_key(s: State, root_player: Player) -> str:
    # Used for caching LLM evaluations
    return "".join(s.board) + f"|to={s.player_to_move}|root={root_player}"