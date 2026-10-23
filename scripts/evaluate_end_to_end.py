import argparse
import json
import logging
import tempfile
import time
from pathlib import Path

import mlflow

from src.core.config import DATA_PATHS
from src.core.logging import configure_logging
from src.evaluation.end_to_end_evaluator import EndToEndEvaluator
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
    resolve_recipes_path,
    resolve_snapshot_folder,
    tokenizer_for,
)
from src.evaluation.judge_prompts import judge_prompt_hash


logger = logging.getLogger(__name__)

_MLFLOW_EXPERIMENT = "rag-end-to-end-eval"

# Dense serving answers the top-k retriever hits with no reranking stage.
_DENSE_SERVING_K = 3


def parse_args():
    parser = argparse.ArgumentParser()
    add_common_args(parser, with_probe=False)
    parser.add_argument(
        "--retrieval", type=str, required=True,
        help="Ranked-id JSON written by evaluate_retrieval --out.",
    )
    return parser.parse_args()


def _serving_k(snapshot) -> int:
    """The context window size the pipeline serves: k for dense, final_top_k
    for hybrid, which is already deduped to whole recipes."""
    if snapshot.retrieval_strategy == "hybrid":
        return snapshot.base_config["hybrid"]["prompt"]["final_top_k"]
    return snapshot.base_config["retriever"].get("top_k", _DENSE_SERVING_K)


def _load_retrieval(path: str, snapshot_name: str) -> tuple[int, dict[str, list[int]]]:
    """The ranked ids the retrieval stage saved for this snapshot."""
    data = json.loads(Path(path).read_text())
    if data.get("snapshot_name") != snapshot_name:
        raise SystemExit(
            f"retrieval artifact is for {data.get('snapshot_name')!r}, "
            f"not {snapshot_name!r}"
        )
    rows = data.get("slices", {}).get("retrieval")
    if rows is None:
        raise SystemExit(
            "retrieval artifact has no 'retrieval' slice; rerun "
            "evaluate_retrieval without --queries"
        )
    ranked = {}
    for row in rows:
        query_id = row.get("query_id")
        if query_id is None:
            raise SystemExit("retrieval artifact row has no query_id")
        ranked[query_id] = list(row["retrieved_ids"])
    return int(data["serving_k"]), ranked


def _print_results(results: dict) -> None:
    print("\n[e2e] slice")
    print_scores(results["slice"])
    for query_type, scores in results["query_type"].items():
        print(f"  [{query_type}]")
        print_scores(scores, indent="    ")
    for bucket, scores in results["retrieval_hit"].items():
        print(f"  [retrieval {bucket}]")
        print_scores(scores, indent="    ")


def main():
    configure_logging()
    args = parse_args()

    folder = resolve_snapshot_folder(args.snapshot)
    snapshot = load_snapshot(folder)
    strategy = snapshot.retrieval_strategy
    k = _serving_k(snapshot)
    logger.info("evaluating end-to-end strategy=%s snapshot=%s k=%d", strategy, folder, k)

    recipes_path = resolve_recipes_path(snapshot)
    recipes_by_id = load_recipes_by_id(recipes_path)
    serving_k, retrieval = _load_retrieval(args.retrieval, folder)
    if serving_k != k:
        raise SystemExit(
            f"retrieval artifact saved k={serving_k}, snapshot serves k={k}"
        )

    judge_cfg = judge_config()
    rows = load_rows(DATA_PATHS["eval_retrieval_queries"], limit=args.limit)
    logger.info("evaluating retrieval rows=%d", len(rows))

    tokenizer = tokenizer_for(snapshot)
    prompt_builder = build_prompt_builder(snapshot, tokenizer)
    generator = build_generator(snapshot, tokenizer)

    evaluator = EndToEndEvaluator(
        prompt_builder=prompt_builder,
        generator=generator,
        judge=build_judge(judge_cfg),
        recipes_by_id=recipes_by_id,
        retrieval=retrieval,
        k=k,
        judge_calls=judge_cfg["judge_calls"],
    )
    results = evaluator.evaluate(rows)

    if args.no_mlflow:
        _print_results(results)
        return

    run_name = f"eval-e2e-{strategy}-{folder}-{time.strftime('%Y%m%d-%H%M%S')}"
    logger.info("logging run %s", run_name)

    with begin_mlflow_run(_MLFLOW_EXPERIMENT, run_name):
        gen_cfg = snapshot.base_config["generator"]
        params = {
            "strategy": strategy,
            "snapshot_name": folder,
            "dataset_key": snapshot.dataset_key,
            "serving_k": k,
            "generator_model_id": gen_cfg["model_id"],
            "generator_adapter_path": gen_cfg.get("adapter_path") or "",
            "judge_model_id": judge_cfg["model_id"],
            "judge_temperature": judge_cfg["temperature"],
            "judge_calls": judge_cfg["judge_calls"],
            "judge_prompt_hash": judge_prompt_hash(),
            "rows": len(rows),
            "eval_file": DATA_PATHS["eval_retrieval_queries"],
            "retrieval_file": args.retrieval,
        }
        if judge_cfg.get("seed") is not None:
            params["judge_seed"] = judge_cfg["seed"]
        if args.limit is not None:
            params["limit"] = args.limit
        mlflow.log_params(params)

        for metric, value in results["slice"].items():
            mlflow.log_metric(metric, value)
        for query_type, scores in results["query_type"].items():
            for metric, value in scores.items():
                mlflow.log_metric(f"{query_type}.{metric}", value)
        for bucket, scores in results["retrieval_hit"].items():
            for metric, value in scores.items():
                mlflow.log_metric(f"retrieval.{bucket}.{metric}", value)

        mlflow.log_artifact(DATA_PATHS["eval_retrieval_queries"])
        mlflow.log_artifact(args.retrieval)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results_e2e.json"
            out.write_text(json.dumps(results["per_row"], indent=2))
            mlflow.log_artifact(str(out))


if __name__ == "__main__":
    main()
