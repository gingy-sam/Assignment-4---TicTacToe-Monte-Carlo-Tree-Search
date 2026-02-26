from __future__ import annotations

import os
import time
import random
from dataclasses import dataclass, asdict
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd

from src.tictactoe import State, initial_state, apply_move, is_terminal, winner
from src.mcts_baseline import mcts_search_baseline
from src.mcts_llm import mcts_search_llm
from src.llm_client import LLMValueClient
from src.minimax import minimax_best_move


@dataclass
class MatchResult:
    matchup: str
    iterations: int
    games: int
    X_wins: int
    O_wins: int
    draws: int
    avg_time_per_move_X: float
    avg_time_per_move_O: float
    llm_calls: int
    llm_cache_hits: int
    llm_cache_misses: int


def play_game(
    choose_move_X: Callable[[State], int],
    choose_move_O: Callable[[State], int],
    seed: int,
) -> Tuple[str, float, float]:
    """
    Returns (outcome, avg_time_X, avg_time_O)
    outcome: "X", "O", "D"
    """
    rng = random.Random(seed)
    s = initial_state()

    tX = 0.0
    tO = 0.0
    nX = 0
    nO = 0

    while not is_terminal(s):
        if s.player_to_move == "X":
            start = time.perf_counter()
            mv = choose_move_X(s)
            tX += time.perf_counter() - start
            nX += 1
        else:
            start = time.perf_counter()
            mv = choose_move_O(s)
            tO += time.perf_counter() - start
            nO += 1

        s = apply_move(s, mv)

    w = winner(s)
    if w is None:
        outcome = "D"
    else:
        outcome = w

    avgX = tX / nX if nX else 0.0
    avgO = tO / nO if nO else 0.0
    return outcome, avgX, avgO


def run_matchup(
    matchup_name: str,
    iterations: int,
    games: int,
    llm: Optional[LLMValueClient] = None,
    seed_base: int = 12345,
) -> MatchResult:
    X_wins = O_wins = draws = 0
    time_X = 0.0
    time_O = 0.0

    # Define agent move functions
    if matchup_name == "baseline_vs_llm":
        assert llm is not None

        def X_agent(s: State) -> int:
            return mcts_search_baseline(s, iterations=iterations, seed=seed_base).move

        def O_agent(s: State) -> int:
            return mcts_search_llm(s, llm=llm, iterations=iterations, seed=seed_base).move

    elif matchup_name == "baseline_vs_minimax":
        def X_agent(s: State) -> int:
            return mcts_search_baseline(s, iterations=iterations, seed=seed_base).move

        def O_agent(s: State) -> int:
            return minimax_best_move(s)

    elif matchup_name == "llm_vs_minimax":
        assert llm is not None

        def X_agent(s: State) -> int:
            return mcts_search_llm(s, llm=llm, iterations=iterations, seed=seed_base).move

        def O_agent(s: State) -> int:
            return minimax_best_move(s)

    else:
        raise ValueError(f"Unknown matchup: {matchup_name}")

    # Alternate who starts by swapping agents every other game
    for g in range(games):
        seed = seed_base + g
        if g % 2 == 0:
            outcome, avgX, avgO = play_game(X_agent, O_agent, seed=seed)
        else:
            outcome, avgO, avgX = play_game(O_agent, X_agent, seed=seed)  # swapped

            # If swapped, outcome labels are still X/O from board, but agents swapped roles.
            # That's OK because we are counting board winners, not "agent winners".

        if outcome == "X":
            X_wins += 1
        elif outcome == "O":
            O_wins += 1
        else:
            draws += 1

        time_X += avgX
        time_O += avgO

    avg_time_per_move_X = time_X / games
    avg_time_per_move_O = time_O / games

    llm_calls = llm.stats.calls if llm else 0
    llm_hits = llm.stats.cache_hits if llm else 0
    llm_misses = llm.stats.cache_misses if llm else 0

    return MatchResult(
        matchup=matchup_name,
        iterations=iterations,
        games=games,
        X_wins=X_wins,
        O_wins=O_wins,
        draws=draws,
        avg_time_per_move_X=avg_time_per_move_X,
        avg_time_per_move_O=avg_time_per_move_O,
        llm_calls=llm_calls,
        llm_cache_hits=llm_hits,
        llm_cache_misses=llm_misses,
    )


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)

    ITER_BUDGETS = [10, 50, 100, 500]
    GAMES = 100

    # LLM client (only used for matchups that require it)
    llm = LLMValueClient(model=os.environ.get("MODEL_NAME"), cache_path="results/llm_cache.json")

    rows: List[Dict] = []
    for it in ITER_BUDGETS:
        # Reset counters per iteration budget for cleaner reporting
        llm.stats.calls = llm.stats.cache_hits = llm.stats.cache_misses = 0

        rows.append(asdict(run_matchup("baseline_vs_llm", iterations=it, games=GAMES, llm=llm)))
        rows.append(asdict(run_matchup("baseline_vs_minimax", iterations=it, games=GAMES)))
        rows.append(asdict(run_matchup("llm_vs_minimax", iterations=it, games=GAMES, llm=llm)))

    df = pd.DataFrame(rows)
    out_csv = "results/summary.csv"
    df.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv}")
    print(df)