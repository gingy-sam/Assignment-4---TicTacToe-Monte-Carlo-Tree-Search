from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from .tictactoe import State, legal_moves, apply_move, is_terminal, result_value_terminal
from .mcts_common import Node


@dataclass
class MCTSResult:
    move: int
    root_visits: int
    chosen_child_visits: int
    chosen_child_value: float  # W/N estimate
    root_value: float          # root W/N estimate


def random_rollout_value(state: State, root_player: str, rng: random.Random) -> float:
    s = state
    while not is_terminal(s):
        moves = legal_moves(s)
        m = rng.choice(moves)
        s = apply_move(s, m)
    return result_value_terminal(s, perspective=root_player)


def mcts_search_baseline(
    root_state: State,
    iterations: int,
    c: float = 1.4,
    seed: Optional[int] = None,
) -> MCTSResult:
    rng = random.Random(seed)
    root_player = root_state.player_to_move  # evaluate from root player's perspective

    root = Node(state=root_state, root_player=root_player)

    for _ in range(iterations):
        node = root

        # 1) Selection: follow UCB until a node that can be expanded (or terminal)
        while (not is_terminal(node.state)) and node.is_fully_expanded():
            node = node.best_child_ucb(c=c)

        # 2) Expansion: expand one untried move
        if (not is_terminal(node.state)) and (not node.is_fully_expanded()):
            move = rng.choice(node.untried_moves)
            node = node.add_child(move)

        # 3) Simulation: random rollout to terminal
        value = random_rollout_value(node.state, root_player=root_player, rng=rng)

        # 4) Backpropagation: update stats up to root (root perspective always)
        cur = node
        while cur is not None:
            cur.N += 1
            cur.W += value
            cur = cur.parent

    best_move = root.most_visited_child_move()
    best_child = root.children[best_move]
    chosen_est = best_child.W / best_child.N if best_child.N > 0 else 0.0
    root_est = root.W / root.N if root.N > 0 else 0.0

    return MCTSResult(
        move=best_move,
        root_visits=root.N,
        chosen_child_visits=best_child.N,
        chosen_child_value=chosen_est,
        root_value=root_est,
    )