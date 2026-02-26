from __future__ import annotations

from functools import lru_cache
from typing import Optional, Tuple

from .tictactoe import State, legal_moves, apply_move, is_terminal, result_value_terminal


@lru_cache(maxsize=None)
def _minimax_value(board: Tuple[str, ...], player_to_move: str, perspective: str) -> float:
    s = State(board=board, player_to_move=player_to_move)
    if is_terminal(s):
        return result_value_terminal(s, perspective=perspective)

    moves = legal_moves(s)
    # If it's perspective's turn, maximize perspective's outcome; else minimize it.
    if player_to_move == perspective:
        best = -1.0
        for m in moves:
            ns = apply_move(s, m)
            best = max(best, _minimax_value(ns.board, ns.player_to_move, perspective))
        return best
    else:
        best = 2.0
        for m in moves:
            ns = apply_move(s, m)
            best = min(best, _minimax_value(ns.board, ns.player_to_move, perspective))
        return best


def minimax_best_move(state: State) -> int:
    perspective = state.player_to_move
    best_move = None
    best_val = -1.0
    for m in legal_moves(state):
        ns = apply_move(state, m)
        val = _minimax_value(ns.board, ns.player_to_move, perspective)
        if val > best_val:
            best_val = val
            best_move = m
    assert best_move is not None
    return best_move