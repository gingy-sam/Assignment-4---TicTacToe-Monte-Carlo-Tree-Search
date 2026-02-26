from __future__ import annotations

import os
import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = "results/summary.csv"

if __name__ == "__main__":
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Missing {CSV_PATH}. Run experiments/run_tournament.py first.")

    df = pd.read_csv(CSV_PATH)
    os.makedirs("results/plots", exist_ok=True)

    # Compute win rates for X and O and draw rate
    df["X_win_rate"] = df["X_wins"] / df["games"]
    df["O_win_rate"] = df["O_wins"] / df["games"]
    df["draw_rate"] = df["draws"] / df["games"]

    # Plot draw rate by iterations for baseline_vs_llm
    sub = df[df["matchup"] == "baseline_vs_llm"].sort_values("iterations")

    plt.figure()
    plt.plot(sub["iterations"], sub["draw_rate"], marker="o")
    plt.xlabel("MCTS iterations per move")
    plt.ylabel("Draw rate")
    plt.title("Baseline vs LLM: Draw rate vs iterations")
    plt.savefig("results/plots/draw_rate_baseline_vs_llm.png", dpi=200)
    plt.close()

    # Plot avg time per move (X and O) by iterations for baseline_vs_llm
    plt.figure()
    plt.plot(sub["iterations"], sub["avg_time_per_move_X"], marker="o", label="X agent time/move")
    plt.plot(sub["iterations"], sub["avg_time_per_move_O"], marker="o", label="O agent time/move")
    plt.xlabel("MCTS iterations per move")
    plt.ylabel("Avg time per move (seconds)")
    plt.title("Baseline vs LLM: Time per move vs iterations")
    plt.legend()
    plt.savefig("results/plots/time_per_move_baseline_vs_llm.png", dpi=200)
    plt.close()

    print("Wrote plots to results/plots/")