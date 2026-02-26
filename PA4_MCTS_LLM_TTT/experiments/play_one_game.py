from __future__ import annotations

from src.tictactoe import initial_state, apply_move, pretty_board, is_terminal, winner

if __name__ == "__main__":
    s = initial_state()
    print("Initial:\n", pretty_board(s.board))

    # quick manual sequence
    for mv in [0, 4, 1, 3, 2]:  # X wins on top row
        s = apply_move(s, mv)
        print("\nMove:", mv)
        print(pretty_board(s.board))

    print("\nTerminal:", is_terminal(s))
    print("Winner:", winner(s))