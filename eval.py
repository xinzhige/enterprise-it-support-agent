from __future__ import annotations

import json
from pathlib import Path

from agent import run_it_support_agent
from models import EvalExample


DATASET_PATH = Path(__file__).parent / "data" / "eval_dataset.json"


def load_dataset() -> list[EvalExample]:
    rows = json.loads(DATASET_PATH.read_text())
    return [EvalExample.model_validate(row) for row in rows]


def main() -> None:
    dataset = load_dataset()
    intent_hits = 0
    action_hits = 0

    for index, example in enumerate(dataset, start=1):
        result = run_it_support_agent(example.user_query)
        predicted_intent = result.trace.predicted_intent.intent
        predicted_action = result.trace.selected_tool or "answer_only"

        intent_ok = predicted_intent == example.expected_intent
        action_ok = predicted_action == example.expected_action
        intent_hits += int(intent_ok)
        action_hits += int(action_ok)

        print(f"[{index:02d}] query={example.user_query}")
        print(f"     intent: predicted={predicted_intent.value} expected={example.expected_intent.value} match={intent_ok}")
        print(f"     action: predicted={predicted_action} expected={example.expected_action} match={action_ok}")

    total = len(dataset)
    accuracy = (intent_hits / total) * 100
    success_rate = (action_hits / total) * 100

    print("\nEvaluation Summary")
    print(f"Intent classification accuracy: {accuracy:.1f}%")
    print(f"Task success rate: {success_rate:.1f}%")


if __name__ == "__main__":
    main()
