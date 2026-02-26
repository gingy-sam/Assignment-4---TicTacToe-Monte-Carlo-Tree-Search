from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from .tictactoe import State, is_terminal
from .mcts_common import Node
from .llm_client import LLMValueClient


@dataclass
class MCTSLLMResult:
    move: int
    root_visits: int
    chosen_child_visits: int
    chosen_child_value: float
    root_value: float


def mcts_search_llm(
    root_state: State,
    llm: LLMValueClient,
    iterations: int,
    c: float = 1.4,
    seed: Optional[int] = None,
) -> MCTSLLMResult:
    rng = random.Random(seed)
    root_player = root_state.player_to_move

    root = Node(state=root_state, root_player=root_player)

    for _ in range(iterations):
        node = root

        # 1) Selection
        while (not is_terminal(node.state)) and node.is_fully_expanded():
            node = node.best_child_ucb(c=c)

        # 2) Expansion
        if (not is_terminal(node.state)) and (not node.is_fully_expanded()):
            move = rng.choice(node.untried_moves)
            node = node.add_child(move)

        # 3) "Simulation" replaced by LLM evaluation (value in [0,1] for root_player)
        value = llm.evaluate(node.state, root_player=root_player)

        # 4) Backpropagation (root_player perspective always)
        cur = node
        while cur is not None:
            cur.N += 1
            cur.W += value
            cur = cur.parent

    best_move = root.most_visited_child_move()
    best_child = root.children[best_move]
    chosen_est = best_child.W / best_child.N if best_child.N > 0 else 0.0
    root_est = root.W / root.N if root.N > 0 else 0.0

    return MCTSLLMResult(
        move=best_move,
        root_visits=root.N,
        chosen_child_visits=best_child.N,
        chosen_child_value=chosen_est,
        root_value=root_est,
    )