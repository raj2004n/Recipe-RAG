import argparse
import json
import logging
import tempfile
import time
from pathlib import Path

import mlflow

from src.core.checksum import file_checksum
from src.core.config import DATA_PATHS
from src.core.logging import configure_logging
from src.evaluation.end_to_end_evaluator import (
    EndToEndEvaluator,
    read_jsonl,
    tag_vector,
)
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
        help="Ranked-id JSON written by evaluate_retrieval --out; a hybrid "
             "artifact must come from an --arms run.",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Reuse the answers and judged rows already in the results file "
             "and judge only what is missing, instead of starting over.",
    )
    return parser.parse_args()


def _serving_k(snapshot) -> int:
    """The context window size the pipeline serves: k for dense, final_top_k
    for hybrid, which is already deduped to whole recipes."""
    if snapshot.retrieval_strategy == "hybrid":
        return snapshot.base_config["hybrid"]["prompt"]["final_top_k"]
    return snapshot.base_config["retriever"].get("top_k", _DENSE_SERVING_K)


def _slice_rows(data: dict, name: str, rerun: str) -> list[dict]:
    """One slice's rows, refusing an artifact that does not carry it."""
    rows = data.get("slices", {}).get(name)
    if rows is None:
        raise SystemExit(
            f"retrieval artifact has no {name!r} slice; rerun {rerun}"
        )
    return rows


def _rankings(rows: list[dict], field: str) -> dict[str, list[int]]:
    """A slice's per-row ranking from the named field."""
    ranked = {}
    for row in rows:
        query_id = row.get("query_id")
        if query_id is None:
            raise SystemExit("retrieval artifact row has no query_id")
        if field not in row:
            raise SystemExit(
                f"retrieval artifact row has no {field!r}; rerun "
                "evaluate_retrieval --out with the current writer"
            )
        ranked[query_id] = list(row[field])
    return ranked


def _load_retrieval(
    path: str, snapshot_name: str, strategy: str
) -> tuple[int, dict[str, list[int]], dict[str, dict[str, list[int]]]]:
    """The serving k, the served ids and the full retriever rankings per row."""
    data = json.loads(Path(path).read_text())
    if data.get("snapshot_name") != snapshot_name:
        raise SystemExit(
            f"retrieval artifact is for {data.get('snapshot_name')!r}, "
            f"not {snapshot_name!r}"
        )
    if strategy == "hybrid":
        rerun = "evaluate_retrieval --arms --queries <file> --out <path>"
        served = _rankings(
            _slice_rows(data, "fused+rerank", rerun), "served_ids"
        )
        arms = {
            arm: _rankings(
                _slice_rows(data, arm, rerun), "retrieved_ids"
            )
            for arm in ("dense", "sparse")
        }
    elif strategy == "dense":
        rows = _slice_rows(
            data, "retrieval", "evaluate_retrieval --out <path>"
        )
        served = _rankings(rows, "served_ids")
        arms = {"dense": _rankings(rows, "retrieved_ids")}
    else:
        raise SystemExit(f"unsupported retrieval strategy {strategy!r}")
    return int(data["serving_k"]), served, arms


def _load_recipe_tags(path: str) -> dict[int, tuple]:
    """The tag vector for every recipe in the tags file."""
    tags = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        tags[record["recipe_id"]] = tag_vector(record)
    return tags


def _row_key(row: dict) -> str:
    """The key a row's ranked ids and stored results are held under."""
    return row["query_id"] if row.get("query_id") is not None else row["query"]


def _resume_state(
    out_path: Path, rows: list[dict], manifest: dict
) -> list[dict]:
    """The judged rows from an earlier run, refusing a run that differs."""
    records = read_jsonl(out_path)
    if not records:
        raise SystemExit(f"nothing to resume in {out_path}")
    stored = records[0].get("manifest")
    if stored is None:
        raise SystemExit(
            f"{out_path} carries no run manifest; rerun without --resume"
        )
    for field, value in manifest.items():
        if stored.get(field) != value:
            raise SystemExit(
                f"cannot resume: {field} is {stored.get(field)!r} in "
                f"{out_path}, {value!r} in this run; delete "
                f"{out_path} and the answers file to start over"
            )
    judged = records[1:]
    known = {_row_key(row) for row in rows}
    keys = [_row_key(row) for row in judged]
    unknown = [key for key in keys if key not in known]
    if unknown:
        raise SystemExit(
            f"{out_path} holds {len(unknown)} rows this run does not, "
            f"first: {unknown[0]!r}"
        )
    if len(set(keys)) != len(keys):
        raise SystemExit(f"{out_path} holds a row more than once")
    return judged


def _print_results(results: dict) -> None:
    print("\n[e2e] slice")
    print_scores(results["slice"])
    for query_type, scores in results["query_type"].items():
        print(f"  [{query_type}]")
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
    recipe_tags = _load_recipe_tags(DATA_PATHS["eval_recipe_tags"])
    serving_k, retrieval, retrieval_arms = _load_retrieval(
        args.retrieval, folder, strategy
    )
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
        retrieval_arms=retrieval_arms,
        recipe_tags=recipe_tags,
        k=k,
        judge_calls=judge_cfg["judge_calls"],
    )
    out_path = Path(DATA_PATHS["eval_end_to_end_results"])
    answers_path = Path(DATA_PATHS["eval_end_to_end_answers"])
    manifest = {
        "snapshot": folder,
        "retrieval": args.retrieval,
        "retrieval_checksum": file_checksum(Path(args.retrieval)),
        "serving_k": k,
        "judge_model_id": judge_cfg["model_id"],
        "judge_prompt_hash": judge_prompt_hash(),
        "judge_calls": judge_cfg["judge_calls"],
        "rows": len(rows),
    }
    if args.resume:
        judged = _resume_state(out_path, rows, manifest)
        logger.info(
            "resuming %s: %d of %d rows already judged",
            out_path, len(judged), len(rows),
        )
    else:
        judged = []
        answers_path.write_text("")
        logger.info("writing %s and %s", out_path, answers_path)

    with out_path.open("a" if args.resume else "w") as sink:

        def on_row(row):
            sink.write(json.dumps(row) + "\n")
            sink.flush()

        if not args.resume:
            sink.write(json.dumps({"manifest": manifest}) + "\n")
            sink.flush()

        results = evaluator.evaluate(
            rows, answers_path=answers_path, judged=judged, on_row=on_row
        )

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
            "recipe_tags_file": DATA_PATHS["eval_recipe_tags"],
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

        mlflow.log_artifact(DATA_PATHS["eval_retrieval_queries"])
        mlflow.log_artifact(args.retrieval)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results_e2e.json"
            out.write_text(json.dumps(results["per_row"], indent=2))
            mlflow.log_artifact(str(out))


if __name__ == "__main__":
    main()
