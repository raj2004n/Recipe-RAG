import argparse
from pathlib import Path

from src.core.config import DATA_PATHS
from src.core.logging import configure_logging
from src.corpus.descriptions import (
    MAX_WORKERS,
    MODEL_ID,
    TOKEN_BUDGET,
    describe_recipes,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Write a prose description of every recipe in the cleaned corpus, "
            "measured against the encoder's token budget."
        )
    )
    parser.add_argument(
        "--recipes",
        type=str,
        default=DATA_PATHS["cleaned_recipes"],
        help="Cleaned corpus to describe. Defaults to configs/paths_config.yaml.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output jsonl path. Defaults to data/descriptions/recipe_descriptions_<date>.jsonl.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Describe only the first N recipes, in recipe_id order.",
    )
    parser.add_argument(
        "--recipe-ids",
        type=int,
        nargs="+",
        default=None,
        help="Describe only these recipe ids.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=MAX_WORKERS,
        help=f"Concurrent calls. Defaults to {MAX_WORKERS}.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_ID,
        help=f"Ollama model id. Defaults to {MODEL_ID}.",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=TOKEN_BUDGET,
        help=f"Encoder token budget per description. Defaults to {TOKEN_BUDGET}.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep the descriptions already in the output and write only the missing ones.",
    )
    parser.add_argument(
        "--show-raw",
        action="store_true",
        help="Print the model's complete response for each recipe, reasoning included.",
    )
    args = parser.parse_args()

    configure_logging()
    raise SystemExit(describe_recipes(
        recipes_path=Path(args.recipes),
        output_path=Path(args.out) if args.out else None,
        model_id=args.model,
        token_budget=args.budget,
        limit=args.limit,
        workers=args.workers,
        resume=args.resume,
        show_raw=args.show_raw,
        recipe_ids=args.recipe_ids,
    ))


if __name__ == "__main__":
    main()
