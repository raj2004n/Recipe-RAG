import argparse
import json
import logging
import statistics
import time
from pathlib import Path

from matplotlib.figure import Figure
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

_EXPERIMENT = "rag-rerank-shift"
_ARM_COLORS = {"dense": "#4C78A8", "sparse": "#F58518"}
_MOVE_COLORS = (("up", "moved_up_rate", "#54A24B"),
                ("unchanged", "unchanged_rate", "#B0B0B0"),
                ("down", "moved_down_rate", "#E45756"))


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
        "--out", type=str, default=None,
        help="Write the per-row shift report to this JSON file as well.",
    )
    return parser.parse_args()


def _dedupe(results) -> list[int]:
    """The distinct recipe ids in a hit list, in hit order."""
    seen: set[int] = set()
    out: list[int] = []
    for result in results:
        recipe_id = result.chunk.recipe_id
        if recipe_id in seen:
            continue
        seen.add(recipe_id)
        out.append(recipe_id)
    return out


def _arm_records(
    ranked: list[tuple[int, float]],
    arm_ids: list[int],
    overall_rank: dict[int, int],
    recipes_by_id: dict[int, dict],
    query_type: str | None,
    both_ids: set[int],
) -> list[dict]:
    """One arm's recipes in reranked order, renumbered from one."""
    members = set(arm_ids)
    records = []
    for new_rank, (recipe_id, score) in enumerate(
        (pair for pair in ranked if pair[0] in members), start=1
    ):
        old_rank = arm_ids.index(recipe_id) + 1
        records.append({
            "query_type": query_type,
            "recipe_id": recipe_id,
            "recipe_name": recipes_by_id.get(recipe_id, {}).get("recipe_name", "?"),
            "old_rank": old_rank,
            "new_rank": new_rank,
            "shift": old_rank - new_rank,
            "rerank_score": float(score),
            "overall_rank": overall_rank[recipe_id],
            "in_both_arms": recipe_id in both_ids,
        })
    return records


def _arm_metrics(records: list[dict], prefix: str) -> dict:
    """Shift and move statistics for one arm or one arm slice."""
    if not records:
        return {}
    shifts = [record["shift"] for record in records]
    metrics = {
        f"{prefix}.ranked_entries": len(records),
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


def _top1_retained(records: list[dict]) -> int:
    """One when the arm's original first recipe is still first, else zero."""
    top = next(
        (record for record in records if record["old_rank"] == 1),
        None,
    )
    return 1 if top is not None and top["new_rank"] == 1 else 0


def _label_bars(ax, bars, values: list[float]) -> None:
    """Write each value above a positive bar or below a negative one."""
    ax.margins(y=0.15)
    reach = max((abs(value) for value in values), default=0.0)
    offset = max(reach * 0.04, 0.02)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + (offset if value >= 0 else -offset),
            f"{value:.2f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=9,
        )


def _plot_overall(metrics: dict) -> Figure:
    """The arms' mean with min/max whiskers, median, absolute shift and move shares."""
    arms = ("dense", "sparse")
    colors = [_ARM_COLORS[arm] for arm in arms]
    fig = Figure(figsize=(11, 7))
    axes = fig.subplots(2, 2)

    mean_ax = axes[0, 0]
    means = [metrics.get(f"{arm}.mean_shift", 0.0) for arm in arms]
    lows = [metrics.get(f"{arm}.min_shift", mean) for arm, mean in zip(arms, means)]
    highs = [metrics.get(f"{arm}.max_shift", mean) for arm, mean in zip(arms, means)]
    lower = [max(0.0, mean - low) for mean, low in zip(means, lows)]
    upper = [max(0.0, high - mean) for mean, high in zip(means, highs)]
    bars = mean_ax.bar(arms, means, yerr=[lower, upper], capsize=6, color=colors)
    mean_ax.axhline(0, color="black", linewidth=0.8)
    mean_ax.set_title("Mean rank shift (whiskers: min to max)", fontsize=10)
    mean_ax.set_ylabel("ranks")
    mean_ax.grid(axis="y", alpha=0.3)
    mean_ax.margins(y=0.25)
    span = max((abs(value) for value in (*means, *lows, *highs)), default=0.0)
    offset = max(span * 0.04, 0.02)
    for bar, mean, low, high in zip(bars, means, lows, highs):
        mean_ax.text(
            bar.get_x() + bar.get_width() / 2,
            high + (offset if high >= 0 else -offset),
            f"{mean:.2f}\n[{low:.0f}, {high:.0f}]",
            ha="center",
            va="bottom" if high >= 0 else "top",
            fontsize=8,
        )

    panels = (
        (axes[0, 1], "median_shift", "Median rank shift"),
        (axes[1, 0], "mean_abs_shift", "Mean absolute rank shift"),
    )
    for ax, key, title in panels:
        values = [metrics.get(f"{arm}.{key}", 0.0) for arm in arms]
        bars = ax.bar(arms, values, color=colors)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("ranks")
        ax.grid(axis="y", alpha=0.3)
        _label_bars(ax, bars, values)

    ax = axes[1, 1]
    bottom = [0.0, 0.0]
    for label, key, color in _MOVE_COLORS:
        values = [metrics.get(f"{arm}.{key}", 0.0) for arm in arms]
        ax.bar(arms, values, bottom=bottom, label=label, color=color)
        bottom = [base + value for base, value in zip(bottom, values)]
    ax.set_title("Share of recipes moving", fontsize=10)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("Cross-encoder rerank shift, dense vs sparse")
    fig.tight_layout()
    return fig


def _plot_by_query_type(metrics: dict) -> Figure | None:
    """Mean absolute shift and mean shift with min/max whiskers per query type."""
    types = sorted({
        key.split(".", 1)[0]
        for key in metrics
        if key.endswith(".mean_abs_shift")
        and key.split(".", 1)[0] not in ("dense", "sparse")
    })
    if not types:
        return None

    positions = list(range(len(types)))
    left = [position - 0.19 for position in positions]
    right = [position + 0.19 for position in positions]
    width = 0.38
    fig = Figure(figsize=(11, 4))
    ax_abs, ax_mean = fig.subplots(1, 2)

    dense_abs = [metrics.get(f"{query_type}.dense.mean_abs_shift", 0.0)
                 for query_type in types]
    sparse_abs = [metrics.get(f"{query_type}.sparse.mean_abs_shift", 0.0)
                  for query_type in types]
    ax_abs.bar(left, dense_abs, width, label="dense", color=_ARM_COLORS["dense"])
    ax_abs.bar(right, sparse_abs, width, label="sparse", color=_ARM_COLORS["sparse"])
    ax_abs.set_xticks(positions)
    ax_abs.set_xticklabels(types)
    ax_abs.set_ylabel("mean absolute rank shift")
    ax_abs.set_title("Mean absolute shift", fontsize=10)
    ax_abs.grid(axis="y", alpha=0.3)
    ax_abs.legend()

    dense_mean = [metrics.get(f"{query_type}.dense.mean_shift", 0.0)
                  for query_type in types]
    sparse_mean = [metrics.get(f"{query_type}.sparse.mean_shift", 0.0)
                   for query_type in types]
    dense_low = [metrics.get(f"{query_type}.dense.min_shift", mean)
                 for query_type, mean in zip(types, dense_mean)]
    sparse_low = [metrics.get(f"{query_type}.sparse.min_shift", mean)
                  for query_type, mean in zip(types, sparse_mean)]
    dense_high = [metrics.get(f"{query_type}.dense.max_shift", mean)
                  for query_type, mean in zip(types, dense_mean)]
    sparse_high = [metrics.get(f"{query_type}.sparse.max_shift", mean)
                   for query_type, mean in zip(types, sparse_mean)]

    def errors(means, lows, highs):
        return [
            [max(0.0, mean - low) for mean, low in zip(means, lows)],
            [max(0.0, high - mean) for mean, high in zip(means, highs)],
        ]

    ax_mean.bar(left, dense_mean, width, yerr=errors(dense_mean, dense_low, dense_high),
                capsize=4, label="dense", color=_ARM_COLORS["dense"])
    ax_mean.bar(right, sparse_mean, width, yerr=errors(sparse_mean, sparse_low, sparse_high),
                capsize=4, label="sparse", color=_ARM_COLORS["sparse"])
    ax_mean.axhline(0, color="black", linewidth=0.8)
    ax_mean.set_xticks(positions)
    ax_mean.set_xticklabels(types)
    ax_mean.set_ylabel("mean rank shift")
    ax_mean.set_title("Mean shift (whiskers: min to max)", fontsize=10)
    ax_mean.grid(axis="y", alpha=0.3)

    fig.suptitle("Rank shift by query type")
    fig.tight_layout()
    return fig


def _figures(metrics: dict) -> dict[str, Figure]:
    """The figures logged with the run."""
    figures = {"rerank_shift_metrics.png": _plot_overall(metrics)}
    by_type = _plot_by_query_type(metrics)
    if by_type is not None:
        figures["rerank_shift_by_query_type.png"] = by_type
    return figures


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
            "rerank shift needs a hybrid snapshot with a cross-encoder reranker"
        )
    reranker._ensure_model()

    recipes_by_id = getattr(pipeline, "recipes_by_id", {})
    texts_by_id = getattr(pipeline, "_rerank_text_by_recipe_id", {})
    if not texts_by_id:
        raise SystemExit(
            "rerank shift needs the union rerank texts, which the hybrid "
            "pipeline builds from the snapshot's descriptions path"
        )

    # A warm-up forward keeps kernel compilation out of the timed rows.
    warm_id = next(iter(texts_by_id))
    reranker.rerank_recipes("warmup", [warm_id], [texts_by_id[warm_id]], top_n=1)

    cfg = snapshot.base_config
    dense_records: list[dict] = []
    sparse_records: list[dict] = []
    per_query: list[dict] = []
    dense_top1: list[int] = []
    sparse_top1: list[int] = []
    rerank_times: list[float] = []
    shared_total = 0

    for index, row in enumerate(rows, start=1):
        query = row["query"]
        dense_ids = [
            recipe_id
            for recipe_id in _dedupe(pipeline.dense_retriever.retrieve(query))
            if recipe_id in texts_by_id
        ]
        sparse_ids = [
            recipe_id
            for recipe_id in _dedupe(pipeline.bm25_retriever.retrieve(query))
            if recipe_id in texts_by_id
        ]

        union: list[int] = []
        seen: set[int] = set()
        for recipe_id in (*dense_ids, *sparse_ids):
            if recipe_id in seen:
                continue
            seen.add(recipe_id)
            union.append(recipe_id)

        dense_rows: list[dict] = []
        sparse_rows: list[dict] = []
        rerank_ms: float | None = None
        if union:
            texts = [texts_by_id[recipe_id] for recipe_id in union]
            started = time.perf_counter()
            ranked = reranker.rerank_recipes(
                query,
                union,
                texts,
                top_n=len(union),
            )
            rerank_ms = (time.perf_counter() - started) * 1000.0
            rerank_times.append(rerank_ms)
            overall_rank = {
                recipe_id: rank
                for rank, (recipe_id, _) in enumerate(ranked, start=1)
            }
            both_ids = set(dense_ids) & set(sparse_ids)
            dense_rows = _arm_records(
                ranked, dense_ids, overall_rank, recipes_by_id,
                row.get("query_type"), both_ids,
            )
            sparse_rows = _arm_records(
                ranked, sparse_ids, overall_rank, recipes_by_id,
                row.get("query_type"), both_ids,
            )
            if dense_rows:
                dense_top1.append(_top1_retained(dense_rows))
            if sparse_rows:
                sparse_top1.append(_top1_retained(sparse_rows))
            dense_records.extend(dense_rows)
            sparse_records.extend(sparse_rows)
            shared_total += len(both_ids)

        per_query.append({
            "query_id": row.get("query_id"),
            "query_type": row.get("query_type"),
            "query": query,
            "gold_recipe_ids": row.get("recipe_ids"),
            "dense_count": len(dense_ids),
            "sparse_count": len(sparse_ids),
            "union_count": len(union),
            "shared_count": len(set(dense_ids) & set(sparse_ids)),
            "rerank_ms": rerank_ms,
            "dense": dense_rows,
            "sparse": sparse_rows,
        })

        if index % 25 == 0:
            logger.info("%d/%d rows", index, len(rows))

    metrics = {
        "rows": len(rows),
        "dense.rows_with_candidates": sum(
            1 for query in per_query if query["dense_count"]
        ),
        "sparse.rows_with_candidates": sum(
            1 for query in per_query if query["sparse_count"]
        ),
        "shared.occurrences": shared_total,
    }
    if dense_top1:
        metrics["dense.top1_retained_rate"] = float(statistics.mean(dense_top1))
    if sparse_top1:
        metrics["sparse.top1_retained_rate"] = float(statistics.mean(sparse_top1))
    if rerank_times:
        metrics.update({
            "rerank.total_ms": float(sum(rerank_times)),
            "rerank.mean_ms": float(statistics.mean(rerank_times)),
            "rerank.median_ms": float(statistics.median(rerank_times)),
            "rerank.min_ms": float(min(rerank_times)),
            "rerank.max_ms": float(max(rerank_times)),
        })
    metrics.update(_arm_metrics(dense_records, "dense"))
    metrics.update(_arm_metrics(sparse_records, "sparse"))

    for query_type in sorted(
        {query["query_type"] for query in per_query if query["query_type"]}
    ):
        metrics.update(_arm_metrics(
            [record for record in dense_records
             if record["query_type"] == query_type],
            f"{query_type}.dense",
        ))
        metrics.update(_arm_metrics(
            [record for record in sparse_records
             if record["query_type"] == query_type],
            f"{query_type}.sparse",
        ))

    payload = {
        "snapshot_name": folder,
        "strategy": snapshot.retrieval_strategy,
        "fusion_strategy": getattr(pipeline, "fusion_strategy", None),
        "eval_file": str(eval_path),
        "rows": per_query,
    }

    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2))
        logger.info("wrote %s", args.out)

    params = {
        "snapshot_name": folder,
        "strategy": snapshot.retrieval_strategy,
        "fusion_strategy": getattr(pipeline, "fusion_strategy", "n/a"),
        "eval_file": str(eval_path),
        "rows": len(rows),
        "limit": args.limit if args.limit is not None else "all",
        "dense_chunk_set": (
            snapshot.indexed_chunk_sets[0].name
            if snapshot.indexed_chunk_sets else "n/a"
        ),
        "sparse_chunk_set": (
            snapshot.bm25_indexed_chunk_sets[0].name
            if snapshot.bm25_indexed_chunk_sets else "n/a"
        ),
        "top_k_dense": cfg["hybrid"]["retrieval"]["top_k_dense"],
        "top_k_sparse": cfg["hybrid"]["retrieval"]["top_k_sparse"],
        "reranker_model_id": cfg["hybrid"]["reranker"]["model_id"],
        "reranker_max_length": cfg["hybrid"]["reranker"]["max_length"],
        "reranker_batch_size": cfg["hybrid"]["reranker"].get("batch_size", 1),
        "final_top_k": cfg["hybrid"]["prompt"]["final_top_k"],
        "candidate_policy": "union_dense_then_sparse",
        "rerank_top_n": "all_union_candidates",
        "timing_scope": "rerank_call_per_query",
    }

    if args.no_mlflow:
        print_scores(metrics)
        return

    run_name = f"rerank-shift-{folder}-{time.strftime('%Y%m%d-%H%M%S')}"
    with begin_mlflow_run(args.experiment, run_name):
        mlflow.set_tags({"run_type": "rerank_shift"})
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_dict(payload, "rerank_shift.json")
        for name, figure in _figures(metrics).items():
            mlflow.log_figure(figure, name)
            figure.clear()
    print(f"logged {run_name} to {args.experiment}")


if __name__ == "__main__":
    main()
