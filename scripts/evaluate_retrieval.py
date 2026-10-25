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
    build_pipeline,
    load_rows,
    load_snapshot,
    print_scores,
    resolve_recipes_path,
    resolve_snapshot_folder,
)
from src.evaluation.retriever_evaluator import RetrievalEvaluator


logger = logging.getLogger(__name__)

_MLFLOW_EXPERIMENT = "rag-retrieval-eval"

# Slice name -> eval file. A slice is scored and reported on its own, never
# blended into another.
_EVAL_SLICES = {
    "golden": DATA_PATHS["eval_golden_prompts"],
    "retrieval": DATA_PATHS["eval_retrieval_queries"],
}

# Hybrid arms scored separately. The two retrievers are scored on their own
# chunk rankings, the fused arm on the fused recipe list, and the last arm on
# the reranked list the pipeline serves.
_ARMS = ("dense", "sparse", "fused", "fused+rerank")


def parse_args():
    parser = argparse.ArgumentParser()
    add_common_args(parser, with_probe=False)
    parser.add_argument(
        "--ks", type=int, nargs="+", default=[1, 2, 3, 5, 10],
        help="k values to score. Defaults to 1 2 3 5 10.",
    )
    parser.add_argument(
        "--queries", type=str, default=None,
        help="Query JSONL to score instead of the golden slice. Rows carry "
             "query, query_type and recipe_ids.",
    )
    parser.add_argument(
        "--arms", action="store_true",
        help="Score each hybrid arm separately: dense, sparse, fused, "
             "fused+rerank.",
    )
    parser.add_argument(
        "--out", type=str, default=None,
        help="Write per-row ranked recipe ids, the snapshot and the serving k "
             "to this JSON file for the end-to-end generation stage.",
    )
    return parser.parse_args()


def _serving_k(snapshot) -> int:
    """The context window the service builds: final_top_k for hybrid, top_k for dense."""
    if snapshot.retrieval_strategy == "hybrid":
        return snapshot.base_config["hybrid"]["prompt"]["final_top_k"]
    return snapshot.base_config["retriever"].get("top_k", 3)


def _retrieve_for(pipeline, strategy):
    """Adapt a pipeline's debug_query to the evaluator's retrieve callable."""
    if strategy == "dense":
        return lambda query, k: [
            r.chunk.recipe_id for r in pipeline.debug_query(query, k)[0]
        ]
    return lambda query, k: [
        r["recipe_id"] for r in pipeline.debug_query(query, k)[0]
    ]


def _recipe_ids(results) -> list[int]:
    """Collapse ranked chunk results to recipe ids in first-seen order."""
    seen: set[int] = set()
    out: list[int] = []
    for result in results:
        recipe_id = result.chunk.recipe_id
        if recipe_id in seen:
            continue
        seen.add(recipe_id)
        out.append(recipe_id)
    return out


def _arm_retrieve_for(pipeline, arm: str, snapshot):
    """A retrieve callable for one hybrid arm at recipe level."""
    top_n = snapshot.base_config["hybrid"]["reranker"]["top_n"]

    def dense(query, k):
        return _recipe_ids(pipeline.dense_retriever.retrieve(query))

    def sparse(query, k):
        return _recipe_ids(pipeline.bm25_retriever.retrieve(query))

    if pipeline.fusion_strategy == "union":
        def fused_union(query, k):
            return pipeline.recipe_candidates(query)

        def reranked_union(query, k):
            return [
                recipe_id
                for recipe_id, _ in pipeline.ranked_recipes(query, top_n=top_n)
            ]

        return {
            "dense": dense,
            "sparse": sparse,
            "fused": fused_union,
            "fused+rerank": reranked_union,
        }[arm]

    def fused_chunks(query):
        return pipeline.fuser.fuse(
            dense=pipeline.dense_retriever.retrieve(query),
            sparse=pipeline.bm25_retriever.retrieve(query),
        )

    def fused(query, k):
        return _recipe_ids(fused_chunks(query))

    def reranked(query, k):
        return _recipe_ids(
            pipeline.reranker.rerank(query, fused_chunks(query), top_n=top_n)
        )

    return {
        "dense": dense,
        "sparse": sparse,
        "fused": fused,
        "fused+rerank": reranked,
    }[arm]


def _write_per_row(
    results: dict,
    path: str,
    snapshot_name: str,
    strategy: str,
    serving_k: int,
) -> None:
    """Write each slice's full per-row ranked ids and the served top k."""
    payload = {
        "snapshot_name": snapshot_name,
        "strategy": strategy,
        "serving_k": serving_k,
        "slices": {
            slice_name: [
                {
                    "query_id": row.get("query_id"),
                    "query": row["query"],
                    "query_type": row.get("query_type"),
                    "recipe_ids": row["recipe_ids"],
                    "retrieved_ids": row["retrieved_ids"],
                    "served_ids": row["retrieved_ids"][:serving_k],
                }
                for row in res["per_row"]
            ]
            for slice_name, res in results.items()
        },
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    logger.info("wrote per-row ranked ids to %s", out)


def _print_arm_table(results: dict, k: int) -> None:
    """Print recall@k with query type down and arm across."""
    query_types = sorted(
        {query_type for res in results.values() for query_type in res["query_type"]}
    )
    print(f"\n[recall@{k}]")
    print("query_type".ljust(12) + "".join(arm.rjust(14) for arm in results))
    for query_type in query_types:
        values = "".join(
            f"{results[arm]['query_type'][query_type][f'recall@{k}']:14.4f}"
            for arm in results
        )
        print(query_type.ljust(12) + values)


def _retrieval_params(snapshot) -> dict:
    """Flatten the retrieval-relevant config for MLflow params."""
    cfg = snapshot.base_config
    params = {}
    for key, value in cfg.get("retriever", {}).items():
        params[f"retriever.{key}"] = value
    for key, value in cfg.get("hybrid", {}).items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                params[f"hybrid.{key}.{sub_key}"] = sub_value
        else:
            params[f"hybrid.{key}"] = value
    return params


def _print_results(results: dict) -> None:
    for slice_name, res in results.items():
        print(f"\n[{slice_name}] slice mean")
        print_scores(res["slice"])
        for query_type, scores in res["query_type"].items():
            print(f"  [{query_type}]")
            print_scores(scores, indent="    ")


def main():
    configure_logging()
    args = parse_args()

    folder = resolve_snapshot_folder(args.snapshot)
    snapshot = load_snapshot(folder)
    strategy = snapshot.retrieval_strategy
    logger.info("evaluating strategy=%s snapshot=%s", strategy, folder)

    recipes_path = (
        resolve_recipes_path(snapshot) if strategy == "hybrid" else None
    )
    pipeline = build_pipeline(snapshot, recipes_path)
    retrieve = _retrieve_for(pipeline, strategy)
    serving_k = _serving_k(snapshot)
    ks = tuple(args.ks)
    if args.out:
        ks = tuple(sorted(set(ks) | {serving_k}))

    if args.queries:
        rows = load_rows(args.queries, limit=args.limit)
        logger.info("evaluating queries=%s rows=%d", args.queries, len(rows))
        if args.arms:
            if strategy != "hybrid":
                raise SystemExit("--arms requires a hybrid snapshot")
            results = {
                arm: RetrievalEvaluator(
                    _arm_retrieve_for(pipeline, arm, snapshot)
                ).evaluate(rows, ks=ks)
                for arm in _ARMS
            }
        else:
            results = {
                "queries": RetrievalEvaluator(retrieve).evaluate(
                    rows, ks=ks
                )
            }
    else:
        evaluator = RetrievalEvaluator(retrieve)
        results = {}
        for slice_name, path in _EVAL_SLICES.items():
            rows = load_rows(path, limit=args.limit)
            logger.info("evaluating slice=%s rows=%d", slice_name, len(rows))
            results[slice_name] = evaluator.evaluate(rows, ks=ks)

    if args.out:
        _write_per_row(results, args.out, folder, strategy, serving_k)

    if args.no_mlflow:
        _print_results(results)
        if args.arms and args.queries:
            _print_arm_table(results, max(ks))
        return

    run_name = (
        f"eval-{strategy}-{folder}-{time.strftime('%Y%m%d-%H%M%S')}"
        + ("-arms" if args.arms else "")
    )
    logger.info("logging run %s", run_name)
    eval_files = [args.queries] if args.queries else list(_EVAL_SLICES.values())

    with begin_mlflow_run(_MLFLOW_EXPERIMENT, run_name):
        params = {
            "strategy": strategy,
            "snapshot_name": folder,
            "dataset_key": snapshot.dataset_key,
            "ks": ",".join(str(k) for k in ks),
            "eval_files": ",".join(eval_files),
        }
        if args.out:
            params["retrieval_out"] = args.out
        if args.limit is not None:
            params["limit"] = args.limit
        mlflow.log_params(params)
        mlflow.log_params(_retrieval_params(snapshot))

        for slice_name, res in results.items():
            for metric, value in res["slice"].items():
                mlflow.log_metric(f"{slice_name}.{metric}", value)
            for query_type, scores in res["query_type"].items():
                for metric, value in scores.items():
                    mlflow.log_metric(f"{slice_name}.{query_type}.{metric}", value)

        for path in eval_files:
            mlflow.log_artifact(path)
        if args.out:
            mlflow.log_artifact(args.out)

        with tempfile.TemporaryDirectory() as tmp:
            for slice_name, res in results.items():
                out = Path(tmp) / f"results_{slice_name}.json"
                out.write_text(json.dumps(res["per_row"], indent=2))
                mlflow.log_artifact(str(out))


if __name__ == "__main__":
    main()
