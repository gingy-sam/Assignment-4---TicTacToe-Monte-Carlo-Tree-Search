# experiments/demo_part1.py
from __future__ import annotations

import os

from src.tictactoe import State, pretty_board, apply_move
from src.mcts_baseline import mcts_search_baseline
from src.mcts_llm import mcts_search_llm
from src.llm_client import LLMValueClient

def make_demo_state() -> State:
    # Example mid-game board:
    # X O ·
    # · X ·
    # O · ·
    board = ("X", "O", " ",
             " ", "X", " ",
             "O", " ", " ")
    return State(board=board, player_to_move="X")

if __name__ == "__main__":
    s = make_demo_state()
    print("=== Demo Board ===")
    print(pretty_board(s.board))
    print("Player to move:", s.player_to_move)

    # Baseline MCTS
    base = mcts_search_baseline(s, iterations=100, seed=0)
    print("\nBaseline MCTS chose move:", base.move, "value_est:", round(base.chosen_child_value, 3))

    # LLM-guided MCTS (low iterations for a fast demo)
    llm = LLMValueClient(
        model=os.environ.get("MODEL_NAME"),
        cache_path="results/llm_cache.json",
        temperature=0.0
    )
    llm_res = mcts_search_llm(s, llm=llm, iterations=10, seed=0)
    print("LLM-guided MCTS chose move:", llm_res.move, "value_est:", round(llm_res.chosen_child_value, 3))
    print("LLM stats:", llm.stats)

    # Show resulting board after LLM move
    s2 = apply_move(s, llm_res.move)
    print("\n=== After LLM move ===")
    print(pretty_board(s2.board))