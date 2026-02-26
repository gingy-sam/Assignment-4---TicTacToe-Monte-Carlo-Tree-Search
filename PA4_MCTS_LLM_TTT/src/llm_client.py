from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from dotenv import load_dotenv

from .tictactoe import State, state_key
from .prompts import SYSTEM_INSTRUCTIONS, make_eval_prompt

# OpenAI Python SDK uses the Responses API as primary interface. :contentReference[oaicite:1]{index=1}
from openai import OpenAI


def clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


@dataclass
class LLMStats:
    calls: int = 0
    cache_hits: int = 0
    cache_misses: int = 0


class LLMValueClient:
    """
    Queries an LLM to estimate root player's win probability for a board position.
    Uses an in-memory cache + optional JSON file cache.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        cache_path: Optional[str] = "results/llm_cache.json",
        temperature: float = 0.0,
    ) -> None:
        load_dotenv()
        self.model = model or os.environ.get("MODEL_NAME", "gpt-4o-mini")
        self.temperature = temperature

        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.cache_path = cache_path
        self.cache: Dict[str, float] = {}
        self.stats = LLMStats()

        if self.cache_path:
            self._load_cache()

    def _load_cache(self) -> None:
        try:
            with open(self.cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                self.cache = {k: float(v) for k, v in data.items()}
        except FileNotFoundError:
            pass
        except Exception:
            # If cache is corrupted, ignore safely
            pass

    def _save_cache(self) -> None:
        if not self.cache_path:
            return
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, indent=2, sort_keys=True)

    def evaluate(self, state: State, root_player: str) -> float:
        key = state_key(state, root_player=root_player)
        if key in self.cache:
            self.stats.cache_hits += 1
            return self.cache[key]

        self.stats.cache_misses += 1
        value = self._query_llm(state, root_player=root_player)
        self.cache[key] = value
        self._save_cache()
        return value

    def _query_llm(self, state: State, root_player: str) -> float:
        self.stats.calls += 1
        prompt = make_eval_prompt(state, root_player=root_player)

        try:
            resp = self.client.responses.create(
                model=self.model,
                instructions=SYSTEM_INSTRUCTIONS,
                input=prompt,
                # Keep it deterministic-ish:
                temperature=self.temperature,
            )
            text = (resp.output_text or "").strip()
            data = json.loads(text)
            value = float(data["value"])
            return clamp01(value)
        except Exception:
            # Fail safe: treat unknown as draw-ish
            return 0.5