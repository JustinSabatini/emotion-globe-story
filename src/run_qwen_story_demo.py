from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.qwen_integration import PromptEchoBackend, TransformersQwenBackend, run_story_loop


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SVAE+vMF controlled Qwen story chunks.")
    parser.add_argument("--data", default="data/emotion_vad_unique.csv")
    parser.add_argument("--pairs", default="data/emotion_vad_pairs.csv")
    parser.add_argument("--backend", choices=["mock", "transformers"], default="mock")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--chunks", type=int, default=6)
    parser.add_argument("--tokens", type=int, default=80)
    args = parser.parse_args()

    if args.backend == "transformers":
        backend = TransformersQwenBackend(model_name=args.model)
    else:
        backend = PromptEchoBackend()

    outputs = run_story_loop(
        backend=backend,
        data_csv=str(Path(args.data)),
        pair_csv=str(Path(args.pairs)),
        max_chunks=args.chunks,
        max_new_tokens=args.tokens,
    )

    print("\n=== Story Output ===\n")
    for idx, chunk in enumerate(outputs, start=1):
        print(f"[{idx}] {chunk}\n")


if __name__ == "__main__":
    main()
