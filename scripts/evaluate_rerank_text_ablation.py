import argparse
import json
import logging
import statistics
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

logger = logging.getLogger(__name__)

_EXPERIMENT = "rag-rerank-text-ablation"
_TOP_KS = (1, 2, 5, 10)


def parse_args():
    parser = argparse.ArgumentParser()
    add_common_args(parser, with_probe=False)
    parser.add_argument(
        "--eval-file", type=str,
        default=DATA_PATHS["eval_retrieval_queries"],
        help="Query JSONL to score. Defaults to the retrieval set used by the "
             "last end-to-end evaluation.",
    )
    parser.add_argument(
        "--experiment", type=str, default=_EXPERIMENT,
        help="MLflow experiment to log the run to.",
    )
    parser.add_argument(
        "--max-length", type=int, default=None,
        help="Override the snapshot's reranker max_length for both variants.",
    )
    parser.add_argument(
        "--out", type=str, default=None,
        help="Write the per-row comparison report to this JSON file as well.",
    )
    return parser.parse_args()


def _overlap(full_order: list[int], desc_order: list[int], k: int) -> float | None:
    """The share of the top k recipes shared by the two rankings."""
    denominator = min(k, len(full_order), len(desc_order))
    if denominator <= 0:
        return None
    return len(set(full_order[:k]) & set(desc_order[:k])) / denominator


def _spearman(
    recipe_ids: list[int],
    full_rank: dict[int, int],
    desc_rank: dict[int, int],
) -> float | None:
    """Spearman correlation of the two rankings over the same candidate set."""
    n = len(recipe_ids)
    if n < 2:
        return None
    squared = sum((full_rank[rid] - desc_rank[rid]) ** 2 for rid in recipe_ids)
    return 1.0 - (6.0 * squared) / (n * (n * n - 1))


def _shift_metrics(records: list[dict], prefix: str) -> dict:
    """Shift statistics for the records of one slice."""
    if not records:
        return {}
    shifts = [record["shift"] for record in records]
    metrics = {
        f"{prefix}.ranked_entries": len(shifts),
        f"{prefix}.mean_shift": float(statistics.mean(shifts)),
        f"{prefix}.median_shift": float(statistics.median(shifts)),
        f"{prefix}.mean_abs_shift": float(
            statistics.mean(abs(shift) for shift in shifts)
        ),
        f"{prefix}.min_shift": int(min(shifts)),
        f"{prefix}.max_shift": int(max(shifts)),
        f"{prefix}.moved_up": sum(1 for shift in shifts if shift > 0),
        f"{prefix}.moved_down": sum(1 for shift in shifts if shift < 0),
        f"{prefix}.unchanged": sum(1 for shift in shifts if shift == 0),
    }
    for name in ("moved_up", "moved_down", "unchanged"):
        metrics[f"{prefix}.{name}_rate"] = (
            metrics[f"{prefix}.{name}"] / len(records)
        )
    return metrics


def _mean(values: list[float]) -> float | None:
    """The arithmetic mean, or None for an empty list."""
    return float(statistics.mean(values)) if values else None


def main() -> None:
    args = parse_args()
    configure_logging()

    eval_path = Path(args.eval_file)
    rows = load_rows(str(eval_path), args.limit)
    if not rows:
        raise SystemExit(f"no rows in {eval_path}")

    folder = resolve_snapshot_folder(args.snapshot)
    snapshot = load_snapshot(folder)
    pipeline = build_pipeline(snapshot, resolve_recipes_path(snapshot))

    reranker = getattr(pipeline, "reranker", None)
    if reranker is None:
        raise SystemExit(
            "rerank text ablation needs a hybrid snapshot with a cross-encoder reranker"
        )
    if args.max_length is not None:
        reranker.max_length = args.max_length
    reranker._ensure_model()

    recipes_by_id = getattr(pipeline, "recipes_by_id", {})
    full_texts_by_id = getattr(pipeline, "_rerank_text_by_recipe_id", {})
    descriptions_by_id = getattr(pipeline, "_description_by_recipe_id", {})
    if not full_texts_by_id or not descriptions_by_id:
        raise SystemExit(
            "rerank text ablation needs the union recipe texts and the "
            "descriptions the hybrid pipeline loads from the dataset paths"
        )

    all_records: list[dict] = []
    per_query: list[dict] = []
    missing_description_candidates = 0

    for index, row in enumerate(rows, start=1):
        query = row["query"]
        recipe_ids = [
            rid for rid in pipeline.recipe_candidates(query)
            if rid in full_texts_by_id
        ]
        if not recipe_ids:
            per_query.append({
                "query_id": row.get("query_id"),
                "query_type": row.get("query_type"),
                "query": query,
                "candidates": 0,
                "full_order": [],
                "desc_order": [],
                "records": [],
                "spearman": None,
                "overlap": {str(k): None for k in _TOP_KS},
            })
            continue

        full_texts = [full_texts_by_id[rid] for rid in recipe_ids]
        desc_texts = [descriptions_by_id.get(rid, "") for rid in recipe_ids]

        full_ranked = reranker.rerank_recipes(
            query, recipe_ids, full_texts, top_n=len(recipe_ids)
        )
        desc_ranked = reranker.rerank_recipes(
            query, recipe_ids, desc_texts, top_n=len(recipe_ids)
        )

        full_order = [rid for rid, _ in full_ranked]
        desc_order = [rid for rid, _ in desc_ranked]
        full_rank = {rid: rank for rank, rid in enumerate(full_order, start=1)}
        desc_rank = {rid: rank for rank, rid in enumerate(desc_order, start=1)}
        full_score = {rid: score for rid, score in full_ranked}
        desc_score = {rid: score for rid, score in desc_ranked}

        records = []
        for rid in recipe_ids:
            has_description = bool(descriptions_by_id.get(rid))
            if not has_description:
                missing_description_candidates += 1
            records.append({
                "query_type": row.get("query_type"),
                "recipe_id": rid,
                "recipe_name": recipes_by_id.get(rid, {}).get("recipe_name", "?"),
                "full_rank": full_rank[rid],
                "desc_rank": desc_rank[rid],
                "shift": full_rank[rid] - desc_rank[rid],
                "full_score": float(full_score[rid]),
                "desc_score": float(desc_score[rid]),
                "has_description": has_description,
            })

        overlaps = {
            str(k): _overlap(full_order, desc_order, k) for k in _TOP_KS
        }
        spearman = _spearman(recipe_ids, full_rank, desc_rank)

        per_query.append({
            "query_id": row.get("query_id"),
            "query_type": row.get("query_type"),
            "query": query,
            "candidates": len(recipe_ids),
            "full_order": full_order,
            "desc_order": desc_order,
            "records": records,
            "spearman": spearman,
            "overlap": overlaps,
        })
        all_records.extend(records)

        if index % 25 == 0:
            logger.info("%d/%d rows", index, len(rows))

    metrics = {
        "queries": len(rows),
        "candidates": len(all_records),
        "missing_description_candidates": missing_description_candidates,
    }
    metrics.update(_shift_metrics(all_records, "shift"))

    for k in _TOP_KS:
        values = [
            query["overlap"][str(k)] for query in per_query
            if query["overlap"][str(k)] is not None
        ]
        value = _mean(values)
        if value is not None:
            metrics[f"overlap.top{k}"] = value

    spearman_values = [
        query["spearman"] for query in per_query
        if query["spearman"] is not None
    ]
    if spearman_values:
        metrics["spearman.mean"] = float(statistics.mean(spearman_values))
        metrics["spearman.median"] = float(statistics.median(spearman_values))

    for query_type in sorted(
        {query["query_type"] for query in per_query if query["query_type"]}
    ):
        typed_records = [
            record for record in all_records
            if record["query_type"] == query_type
        ]
        metrics.update(_shift_metrics(typed_records, f"{query_type}.shift"))
        for k in _TOP_KS:
            values = [
                query["overlap"][str(k)] for query in per_query
                if query["query_type"] == query_type
                and query["overlap"][str(k)] is not None
            ]
            value = _mean(values)
            if value is not None:
                metrics[f"{query_type}.overlap.top{k}"] = value
        typed_spearman = [
            query["spearman"] for query in per_query
            if query["query_type"] == query_type
            and query["spearman"] is not None
        ]
        value = _mean(typed_spearman)
        if value is not None:
            metrics[f"{query_type}.spearman.mean"] = value

    payload = {
        "snapshot_name": folder,
        "eval_file": str(eval_path),
        "shift_definition": "full_rank - description_only_rank",
        "queries": per_query,
    }

    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2))
        logger.info("wrote %s", args.out)

    cfg = snapshot.base_config
    params = {
        "snapshot_name": folder,
        "strategy": snapshot.retrieval_strategy,
        "fusion_strategy": getattr(pipeline, "fusion_strategy", "n/a"),
        "eval_file": str(eval_path),
        "rows": len(rows),
        "limit": args.limit if args.limit is not None else "all",
        "top_k_dense": cfg["hybrid"]["retrieval"]["top_k_dense"],
        "top_k_sparse": cfg["hybrid"]["retrieval"]["top_k_sparse"],
        "reranker_model_id": cfg["hybrid"]["reranker"]["model_id"],
        "reranker_max_length": reranker.max_length,
        "reranker_batch_size": getattr(reranker, "batch_size", 1),
        "full_text": "ingredients+instructions+notes+description",
        "description_text": "description_only",
        "shift_definition": "full_rank - description_only_rank",
        "missing_description_text": "empty_string",
    }

    if args.no_mlflow:
        print_scores(metrics)
        return

    run_name = f"rerank-text-ablation-{folder}-{time.strftime('%Y%m%d-%H%M%S')}"
    with begin_mlflow_run(args.experiment, run_name):
        mlflow.set_tags({"run_type": "rerank_text_ablation"})
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_dict(payload, "rerank_text_ablation.json")
    print(f"logged {run_name} to {args.experiment}")


if __name__ == "__main__":
    main()
