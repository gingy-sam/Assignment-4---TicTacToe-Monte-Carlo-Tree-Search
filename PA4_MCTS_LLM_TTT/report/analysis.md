# PA4: LLM-Guided MCTS for Tic-Tac-Toe

## Method
I implemented two Monte Carlo Tree Search (MCTS) agents for Tic-Tac-Toe:

- **Baseline MCTS**: Uses standard random rollouts in the Simulation phase.
- **LLM-guided MCTS**: Replaces random rollouts with an LLM-based value estimate of the current position, inspired by RAP.

Both agents use identical Selection (UCB1), Expansion, and Backpropagation logic. The only change is how the Simulation/value estimate is obtained.

### LLM details
- Model: (fill in from your run, e.g. `gpt-4o-mini`)
- Prompt: See `src/prompts.py`. The model is asked to return JSON `{"value": number}` representing the win probability for the **root player**.

### Caching
Because MCTS revisits the same states frequently, I cache LLM evaluations by a string key of (board, player-to-move, root player). This reduces repeated API calls and cost/latency.

## Experimental setup
- Iteration budgets: 10, 50, 100, 500 iterations per move
- Matches: 100 games per setting, alternating who starts
- Matchups:
  - baseline vs LLM
  - baseline vs minimax (perfect)
  - LLM vs minimax (perfect)
- Metrics:
  - win/draw/loss rates
  - average time per move
  - LLM calls and cache hit rate

## Results
(Insert your table and/or plots from `results/summary.csv` and `results/plots/`.)

## Discussion
### Did LLM guidance improve quality? When?
(Discuss which iteration counts showed differences.)

### Why Tic-Tac-Toe affects the value of LLM evaluation
Tic-Tac-Toe is a solved, small state-space game. Random rollouts converge quickly and many positions are shallow enough that basic MCTS can become strong with modest iterations.

### Trade-offs: cost and latency
Random rollouts are extremely fast. LLM calls introduce significant latency and token cost. Caching helps, but the LLM approach remains slower.

### When would LLM-guided MCTS help more?
Expected to help more in environments with:
- deeper planning horizons
- larger branching factors
- expensive simulators
- noisy or sparse rewards
- domains where random rollouts are low quality

### Connection to RAP
RAP shows larger gains on complex reasoning/planning tasks where rollouts are not meaningful and the LLM can provide informative reward/confidence signals. Tic-Tac-Toe is too simple, so benefits may be limited compared to RAP’s target tasks.

## Limitations
- LLM evaluations can be inconsistent or miscalibrated.
- Prompting approach is a heuristic “value function,” not ground truth.
- Small game means ceiling effects: optimal play is reachable quickly even without an LLM.