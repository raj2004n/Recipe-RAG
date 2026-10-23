import argparse
import json
import logging
import tempfile
import time
from pathlib import Path

import mlflow

from src.core.config import DATA_PATHS
from src.core.logging import configure_logging
from src.runtime.harness import (
    add_common_args,
    begin_mlflow_run,
    build_generator,
    build_judge,
    build_prompt_builder,
    judge_config,
    load_recipes_by_id,
    load_rows,
    load_snapshot,
    print_scores,
    probe_judge,
    resolve_recipes_path,
    resolve_snapshot_folder,
    tokenizer_for,
)
from src.evaluation.generator_evaluator import GeneratorEvaluator
from src.evaluation.judge_prompts import judge_prompt_hash


logger = logging.getLogger(__name__)

_MLFLOW_EXPERIMENT = "rag-generation-eval"

# The recipe-count sweep's wider limits, applied here so the comparison uses
# the same context and input budget: a 12000-token context and the judge's
# 16384-token window.
MAX_CONTEXT_TOKENS = 12000
MAX_INPUT_TOKENS = 16384


def parse_args():
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    adapter = parser.add_mutually_exclusive_group()
    adapter.add_argument(
        "--no-adapter",
        action="store_true",
        help="Run the snapshot's base checkpoint without its LoRA adapter.",
    )
    adapter.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help="Attach this adapter instead of the snapshot's.",
    )
    return parser.parse_args()


def _print_results(results: dict) -> None:
    print("\n[golden] slice")
    print_scores(results["slice"])
    for query_type, scores in results["query_type"].items():
        print(f"  [{query_type}]")
        print_scores(scores, indent="    ")


def _generation_diagnostics(results: dict, tokenizer, max_new_tokens: int) -> dict:
    """Length and context diagnostics the judged metrics do not carry.

    Output length is measured by re-encoding the generated text without special
    tokens, which is the notebook's approximation of what the decoder produced.
    `capped_rate` is the share of rows whose answer reached the configured cap.
    """
    per_row = results["per_row"]
    if not per_row:
        return {}
    token_counts = [
        len(tokenizer.encode(row["generated"], add_special_tokens=False))
        for row in per_row
    ]
    return {
        "truncated_rate": (
            sum(row["context_truncated"] for row in per_row) / len(per_row)
        ),
        "mean_output_tokens": sum(token_counts) / len(token_counts),
        "max_output_tokens": max(token_counts),
        "capped_rate": (
            sum(count >= max_new_tokens for count in token_counts) / len(token_counts)
        ),
    }


def _print_diagnostics(diagnostics: dict) -> None:
    print("\n[golden] generation diagnostics")
    for metric, value in diagnostics.items():
        if metric == "max_output_tokens":
            print(f"  {metric}: {int(value)}")
        else:
            print(f"  {metric}: {value:.4f}")


def main():
    configure_logging()
    args = parse_args()

    folder = resolve_snapshot_folder(args.snapshot)
    snapshot = load_snapshot(folder)
    strategy = snapshot.retrieval_strategy
    logger.info("evaluating generation strategy=%s snapshot=%s", strategy, folder)

    recipes_path = resolve_recipes_path(snapshot)
    recipes_by_id = load_recipes_by_id(recipes_path)

    judge_cfg = judge_config()
    rows = load_rows(DATA_PATHS["eval_answers"], limit=args.limit, verified=True)
    logger.info("evaluating golden rows=%d", len(rows))

    if args.probe_judge:
        # The probe scores the reference answer as a stand-in response, so it
        # needs neither the tokenizer nor the generator.
        probe_judge(judge_cfg, rows[0], recipes_by_id)
        return

    tokenizer = tokenizer_for(snapshot)
    prompt_builder = build_prompt_builder(snapshot, tokenizer)
    prompt_builder.max_context_tokens = MAX_CONTEXT_TOKENS
    generator = build_generator(
        snapshot,
        tokenizer,
        max_input_tokens=MAX_INPUT_TOKENS,
        adapter_path=args.adapter_path,
        use_adapter=not args.no_adapter,
    )

    evaluator = GeneratorEvaluator(
        prompt_builder=prompt_builder,
        generator=generator,
        judge=build_judge(judge_cfg),
        recipes_by_id=recipes_by_id,
        judge_calls=judge_cfg["judge_calls"],
    )
    results = evaluator.evaluate(rows)
    diagnostics = _generation_diagnostics(
        results, tokenizer, generator.max_new_tokens
    )

    if args.no_mlflow:
        _print_results(results)
        _print_diagnostics(diagnostics)
        return

    run_name = f"eval-gen-{strategy}-{folder}-{time.strftime('%Y%m%d-%H%M%S')}"
    logger.info("logging run %s", run_name)

    with begin_mlflow_run(_MLFLOW_EXPERIMENT, run_name):
        gen_cfg = snapshot.base_config["generator"]
        effective_adapter = (
            None
            if args.no_adapter
            else (args.adapter_path or gen_cfg.get("adapter_path"))
        )
        params = {
            "strategy": strategy,
            "snapshot_name": folder,
            "dataset_key": snapshot.dataset_key,
            "generator_model_id": gen_cfg["model_id"],
            "generator_adapter_path": effective_adapter or "",
            "generator_max_input_tokens": MAX_INPUT_TOKENS,
            "generator_max_new_tokens": gen_cfg["max_new_tokens"],
            "max_context_tokens": prompt_builder.max_context_tokens,
            "judge_model_id": judge_cfg["model_id"],
            "judge_temperature": judge_cfg["temperature"],
            "judge_calls": judge_cfg["judge_calls"],
            "judge_prompt_hash": judge_prompt_hash(),
            "rows": len(rows),
            "eval_file": DATA_PATHS["eval_answers"],
        }
        if judge_cfg.get("seed") is not None:
            params["judge_seed"] = judge_cfg["seed"]
        if args.limit is not None:
            params["limit"] = args.limit
        mlflow.log_params(params)

        for metric, value in results["slice"].items():
            mlflow.log_metric(metric, value)
        for metric, value in diagnostics.items():
            mlflow.log_metric(metric, value)
        for query_type, scores in results["query_type"].items():
            for metric, value in scores.items():
                mlflow.log_metric(f"{query_type}.{metric}", value)

        mlflow.log_artifact(DATA_PATHS["eval_answers"])

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results_golden.json"
            out.write_text(json.dumps(results["per_row"], indent=2))
            mlflow.log_artifact(str(out))


if __name__ == "__main__":
    main()
