from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .tictactoe import State, legal_moves, apply_move, is_terminal

Move = int


@dataclass
class Node:
    state: State
    root_player: str
    parent: Optional["Node"] = None
    move_from_parent: Optional[Move] = None

    children: Dict[Move, "Node"] = field(default_factory=dict)
    untried_moves: List[Move] = field(default_factory=list)

    N: int = 0
    W: float = 0.0  # total value from root_player perspective

    def __post_init__(self) -> None:
        if not self.untried_moves:
            self.untried_moves = legal_moves(self.state)

    def is_fully_expanded(self) -> bool:
        return len(self.untried_moves) == 0

    def best_child_ucb(self, c: float = 1.4) -> "Node":
        if not self.children:
            raise RuntimeError("No children to select from.")

        log_N = math.log(self.N) if self.N > 0 else 0.0

        def ucb(child: "Node") -> float:
            # child.N should be > 0 for UCB selection; in our flow we expand before selecting zero-visit children
            exploitation = child.W / child.N
            exploration = c * math.sqrt(log_N / child.N)
            return exploitation + exploration

        return max(self.children.values(), key=ucb)

    def add_child(self, move: Move) -> "Node":
        if move not in self.untried_moves:
            # could happen if user selects a move twice; guard anyway
            raise RuntimeError("Tried to expand an already-tried move.")

        self.untried_moves.remove(move)
        child_state = apply_move(self.state, move)
        child = Node(
            state=child_state,
            root_player=self.root_player,
            parent=self,
            move_from_parent=move,
        )
        self.children[move] = child
        return child

    def most_visited_child_move(self) -> Move:
        if not self.children:
            raise RuntimeError("No children to choose from.")
        return max(self.children.items(), key=lambda kv: kv[1].N)[0]