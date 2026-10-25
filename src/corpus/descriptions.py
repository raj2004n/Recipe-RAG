import hashlib
import json
import logging
import os
import random
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from ollama import chat
from transformers import AutoTokenizer

from ..core.checksum import file_checksum
from ..domain.recipe_format import recipe_to_string
from ..pairs.manifest import add_to_dvc, write_manifest


logger = logging.getLogger(__name__)

# The descriptions the pass writes, and the model that writes them. The writer is deliberately a
# different family from the model that drafted the retrieval queries, so the descriptions do not
# inherit that model's phrasing.
OUTPUT_DIR = Path("data/descriptions")
MODEL_ID = "glm-5.3-flash:cloud"

# Sampling follows the model card: temperature 1 and top_p 0.95. The seed is passed through, and
# thinking is requested off, though glm-5.3-flash forces it on; the prompt tags the description so
# the reasoning can be dropped.
TEMPERATURE = 1.0
TOP_P = 0.95
SEED = 42
THINK = False
NUM_CTX = 16384
NUM_PREDICT = 1600

# Sampling retries. A call that fails or comes back empty is retried with backoff; a recipe whose
# retries all fail is reported in the manifest rather than dropped from the set.
MAX_RETRIES = 3
BACKOFF_BASE = 2
MAX_WORKERS = 3

# The budget a description is measured against, in the encoder's tokens. The word caps are what the
# model is asked to obey: 512 tokens is about 346 words of this corpus's prose, so the first ask is
# set below that and the rewrite below the first.
ENCODER_MODEL_ID = "BAAI/bge-m3"
TOKEN_BUDGET = 512
WORD_CEILING = 320
REWRITE_WORD_CEILING = 240

# The version of the instructions these descriptions were written under. Changing them means
# changing this, so descriptions written under the old instructions stay identifiable.
METHOD = "recipe-description-v2"

SYSTEM_PROMPT = """You write descriptions of recipes for a search index.

You will be given one recipe: its name, servings, ingredients, instructions, notes, and the site's commentary about the dish. Write a description of the dish and the food it makes.

Describe what the dish is, how it tastes and feels, and what makes it distinct. Name the main ingredients and the technique the way a cook would talk about them. Say when someone would cook or serve it: the meal, the occasion, the weather, the crowd. Say how it is served, what it goes with, and what keeps well. Mention a dietary fact such as vegetarian, vegan, gluten free or dairy free only when the ingredients make it true.

Write plain prose in paragraphs. No title, no headings, no bullet points. Describe the dish itself rather than the recipe as a document, so do not mention the source, the page or the list you were given. Use only what the recipe and its commentary support, and do not invent ingredients, quantities, origins or health claims.

Put the description inside <description> and </description> tags, and write nothing outside them."""


def system_prompt_hash() -> str:
    """A stable fingerprint of the instructions the writer was given, for the manifest."""
    return "sha256:" + hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()


def description_hash(description: str) -> str:
    """A stable fingerprint of one description, so a rerun can be compared against it."""
    return "sha256:" + hashlib.sha256(description.encode()).hexdigest()


def dated_output_paths(stamp: str | None = None) -> tuple[Path, Path]:
    """This pass's descriptions and manifest, dated so a later pass does not land on them."""
    day = stamp or datetime.now(timezone.utc).strftime("%Y%m%d")
    out_path = OUTPUT_DIR / f"recipe_descriptions_{day}.jsonl"
    return out_path, out_path.with_name(f"{out_path.stem}_manifest.json")


def render_recipe(recipe: dict) -> str:
    """The recipe's own text, followed by the site's commentary entries."""
    parts = [recipe_to_string(recipe)]
    info = [
        entry for entry in recipe.get("info", [])
        if (entry.get("content") or "").strip()
    ]
    if info:
        parts.append("About this recipe:")
        for entry in info:
            content = entry["content"].strip()
            group = entry.get("group_name")
            parts.append(f"## {group}\n{content}" if group else content)
    return "\n\n".join(parts)


_DESCRIPTION_OPEN = re.compile(r"<description>", re.IGNORECASE)
_DESCRIPTION_CLOSE = re.compile(r"</description>", re.IGNORECASE)
_DESCRIPTION_BLOCK = re.compile(
    r"<description>(.*?)</description>", re.DOTALL | re.IGNORECASE
)


def extract_description(text: str) -> str | None:
    """The last non-empty description block, or None when either tag is absent."""
    if not (
        _DESCRIPTION_OPEN.search(text)
        and _DESCRIPTION_CLOSE.search(text)
    ):
        return None
    blocks = [block.strip() for block in _DESCRIPTION_BLOCK.findall(text)]
    return next((block for block in reversed(blocks) if block), None)


def user_message(recipe_text: str, word_ceiling: int) -> str:
    """The recipe, the length the description may run to, and the tags it goes inside."""
    return (
        f"{recipe_text}\n\nWrite the description in at most {word_ceiling} words. "
        "Put it inside <description> and </description> tags, with nothing outside them."
    )


class TokenCounter:
    """Counts a text with the encoder's tokenizer, special tokens included."""

    def __init__(self, model_id: str = ENCODER_MODEL_ID):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self._lock = threading.Lock()

    def count(self, text: str) -> int:
        """The number of tokens the encoder will read from this text."""
        with self._lock:
            return len(self.tokenizer(text)["input_ids"])


class DescriptionClient:
    """The writer, called through the local ollama client against a cloud model."""

    def __init__(self, model_id: str = MODEL_ID, temperature: float = TEMPERATURE,
                 top_p: float = TOP_P, seed: int | None = SEED, think: bool = THINK,
                 num_ctx: int = NUM_CTX, num_predict: int = NUM_PREDICT,
                 max_retries: int = MAX_RETRIES, backoff_base: float = BACKOFF_BASE):
        self.model_id = model_id
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        self.think = think
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.max_retries = max_retries
        self.backoff_base = backoff_base

    def _options(self) -> dict:
        """The sampling options sent with every call."""
        options = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "num_ctx": self.num_ctx,
            "num_predict": self.num_predict,
        }
        if self.seed is not None:
            options["seed"] = self.seed
        return options

    def _call(self, recipe_text: str, word_ceiling: int,
              usage: dict) -> tuple[str | None, str | None, str]:
        """One description at one word cap, retried on transport and empty-answer failures."""
        message = user_message(recipe_text, word_ceiling)
        last_error = None
        last_raw = ""
        for attempt in range(self.max_retries):
            try:
                response = chat(
                    model=self.model_id,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": message},
                    ],
                    think=self.think,
                    options=self._options(),
                )
                usage["calls"] += 1
                usage["prompt_tokens"] += response.prompt_eval_count or 0
                usage["output_tokens"] += response.eval_count or 0
                last_raw = response.message.content or ""
                description = extract_description(last_raw)
                if description is None:
                    raise ValueError("the writer returned no <description> block")
                usage["done_reason"] = getattr(response, "done_reason", None)
                return description, None, last_raw
            except Exception as error:  # noqa: BLE001
                last_error = error
                usage["retries"] += 1
                if attempt < self.max_retries - 1:
                    # Jitter so parallel workers do not retry in lockstep.
                    time.sleep(self.backoff_base ** attempt + random.uniform(0, 0.5))
        logger.warning("description call failed for one recipe: %s", last_error)
        return None, str(last_error), last_raw

    def describe(self, recipe_text: str, counter: TokenCounter, token_budget: int,
                 word_ceiling: int,
                 rewrite_word_ceiling: int) -> tuple[str | None, dict, str | None]:
        """A description, rewritten once at a shorter word cap when it runs past the budget."""
        usage = {"prompt_tokens": 0, "output_tokens": 0, "calls": 0, "retries": 0}
        started = time.monotonic()
        text, error, raw = self._call(recipe_text, word_ceiling, usage)
        if text is None:
            usage["raw_output"] = raw
            usage["seconds"] = round(time.monotonic() - started, 2)
            return None, usage, error

        usage["raw_output"] = raw
        first_token_count = counter.count(text)
        token_count = first_token_count
        rewritten = False
        if token_count > token_budget:
            rewrite, rewrite_error, rewrite_raw = self._call(
                recipe_text, rewrite_word_ceiling, usage
            )
            if rewrite is not None:
                text = rewrite
                usage["raw_output"] = rewrite_raw
                token_count = counter.count(text)
                rewritten = True
            else:
                # A failed rewrite leaves the first description in place, flagged as over budget.
                usage["rewrite_error"] = rewrite_error
                usage["rewrite_raw_output"] = rewrite_raw

        usage.update({
            "first_token_count": first_token_count,
            "token_count": token_count,
            "rewritten_for_budget": rewritten,
            "over_budget": token_count > token_budget,
            "seconds": round(time.monotonic() - started, 2),
        })
        return text, usage, None


def describe_one(recipe: dict, client: DescriptionClient, counter: TokenCounter,
                 token_budget: int, created_at: str) -> tuple[dict | None, dict, str | None]:
    """One recipe's description row, or the error that stopped it."""
    text, usage, error = client.describe(
        render_recipe(recipe), counter, token_budget,
        WORD_CEILING, REWRITE_WORD_CEILING,
    )
    if text is None:
        return None, usage, error
    row = {
        "recipe_id": recipe["recipe_id"],
        "recipe_name": recipe["recipe_name"],
        "description": text,
        "description_hash": description_hash(text),
        "word_count": len(text.split()),
        "token_count": usage["token_count"],
        "first_token_count": usage["first_token_count"],
        "token_budget": token_budget,
        "rewritten_for_budget": usage["rewritten_for_budget"],
        "over_budget": usage["over_budget"],
        "done_reason": usage.get("done_reason"),
        "method": METHOD,
        "system_prompt_hash": system_prompt_hash(),
        "writer_model": client.model_id,
        "temperature": client.temperature,
        "top_p": client.top_p,
        "seed": client.seed,
        "thinking": client.think,
        "created_at": created_at,
    }
    return row, usage, None


def _stats(values: list[int]) -> dict | None:
    """Min, mean, median and max, or None when there is nothing to summarise."""
    if not values:
        return None
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "mean": round(sum(ordered) / len(ordered), 2),
        "median": ordered[len(ordered) // 2],
        "max": ordered[-1],
    }


def summarise(rows: list[dict], recipes_in_input: int,
              pending: int | None = None, resumed: int | None = None) -> dict:
    """The counts and length statistics the manifest carries."""
    counts = {
        "recipes_in_input": recipes_in_input,
        "descriptions_written": len(rows),
        "descriptions_resumed": resumed or 0,
        "over_budget": sum(1 for row in rows if row["over_budget"]),
        "rewritten_for_budget": sum(1 for row in rows if row["rewritten_for_budget"]),
    }
    if pending is not None:
        counts["descriptions_pending"] = pending
    return counts


def describe_recipes(recipes_path: Path, output_path: Path | None = None,
                     model_id: str = MODEL_ID, token_budget: int = TOKEN_BUDGET,
                     limit: int | None = None, workers: int = MAX_WORKERS,
                     resume: bool = False, show_raw: bool = False,
                     recipe_ids: list[int] | None = None) -> int:
    """Write one description per recipe, with the rows and a manifest beside them."""
    recipes_path = Path(recipes_path)
    recipes = json.loads(recipes_path.read_text())
    logger.info("read %d recipes from %s", len(recipes), recipes_path)

    requested_ids = set(recipe_ids) if recipe_ids is not None else None
    if requested_ids is not None:
        recipes = [
            recipe for recipe in recipes
            if recipe["recipe_id"] in requested_ids
        ]

    if limit is not None:
        recipes = sorted(recipes, key=lambda recipe: recipe["recipe_id"])[:limit]

    if output_path is None:
        out_path, manifest_path = dated_output_paths()
    else:
        out_path = Path(output_path)
        manifest_path = out_path.with_name(f"{out_path.stem}_manifest.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Whatever the output already holds is read back first, whether or not this pass means to skip
    # it. The file is rewritten from this mapping once the pass ends, so reading it is what keeps a
    # second pass from discarding what the first one finished.
    done: dict[int, dict] = {}
    damaged = 0
    if out_path.exists():
        with out_path.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    # A process killed mid-write leaves its last line half-written.
                    damaged += 1
                    continue
                done[row["recipe_id"]] = row
        logger.info("found %d descriptions already in %s%s", len(done), out_path,
                    f" ({damaged} unreadable line(s) ignored)" if damaged else "")

    pending = [
        recipe for recipe in recipes
        if not (resume and recipe["recipe_id"] in done)
    ]
    counter = TokenCounter()
    client = DescriptionClient(model_id=model_id)
    resumed_count = len(recipes) - len(pending)
    pending_count = len(pending)
    logger.info(
        "describing %d of %d recipes with %s (thinking=%s, temperature=%s, budget=%d tokens)",
        pending_count, len(recipes), client.model_id, client.think,
        client.temperature, token_budget,
    )

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if requested_ids is not None:
        run_kind = "targeted"
    else:
        run_kind = "limited" if limit is not None else "full"
    totals = Counter()
    failures: list[dict] = []

    def manifest_document(state: str, counts: dict, usage: dict,
                          tail: list[dict]) -> dict:
        """The pass's own record. A reader tells a finished file from a killed one by its state."""
        return {
            "created_at": created_at,
            "state": state,
            "run": run_kind,
            "target_recipe_ids": (
                sorted(requested_ids) if requested_ids is not None else None
            ),
            "output": str(out_path),
            "method": METHOD,
            "dataset": {
                "path": str(recipes_path),
                "checksum": file_checksum(recipes_path),
            },
            "writer": {
                "model_id": client.model_id,
                "route": "the local ollama client, against a cloud model",
                "temperature": client.temperature,
                "top_p": client.top_p,
                "seed": client.seed,
                "seed_note": "passed through for reproducible reruns; the provider may ignore it",
                "thinking": client.think,
                "num_ctx": client.num_ctx,
                "num_predict": client.num_predict,
                "max_retries": client.max_retries,
                "workers": workers,
                "system_prompt_hash": system_prompt_hash(),
            },
            "budget": {
                "encoder_model_id": ENCODER_MODEL_ID,
                "counting": "the encoder's tokenizer, special tokens included",
                "token_budget": token_budget,
                "word_ceiling": WORD_CEILING,
                "rewrite_word_ceiling": REWRITE_WORD_CEILING,
            },
            "counts": counts,
            "usage": usage,
            "failures": tail,
        }

    # The manifest goes down before the first call, so a pass that never comes back still leaves a
    # dated record of what it was doing and how much it still owed.
    write_manifest(manifest_path, manifest_document(
        "running",
        summarise(list(done.values()), len(recipes), pending=pending_count,
                  resumed=resumed_count),
        {}, [],
    ))

    def work(recipe: dict):
        return recipe, *describe_one(recipe, client, counter, token_budget, created_at)

    # Rows are appended and flushed as each call returns, so the file is the pass's own progress
    # record and a killed run keeps everything it had finished. The end of the pass re-sorts the
    # file by rename.
    with out_path.open("a") as progress:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(work, recipe) for recipe in pending]
            for future in as_completed(futures):
                recipe, row, usage, error = future.result()
                totals["calls"] += usage["calls"]
                totals["retries"] += usage["retries"]
                totals["prompt_tokens"] += usage["prompt_tokens"]
                totals["output_tokens"] += usage["output_tokens"]
                if show_raw and usage.get("raw_output"):
                    print(f"=== recipe {recipe['recipe_id']}: raw model output ===")
                    print(usage["raw_output"])
                    print("=== end raw model output ===")
                if row is None:
                    failures.append({
                        "recipe_id": recipe["recipe_id"],
                        "error": error,
                        "raw_output": usage.get("raw_output", ""),
                    })
                    logger.warning("no description for recipe %d", recipe["recipe_id"])
                    continue
                done[recipe["recipe_id"]] = row
                progress.write(json.dumps(row) + "\n")
                progress.flush()

    # The finished file holds one row per recipe in id order, whatever order the calls came back in.
    rows = [done[key] for key in sorted(done)]
    temp_path = out_path.with_name(out_path.name + ".tmp")
    with temp_path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    os.replace(temp_path, out_path)

    # A limited run is a scratch slice, so only a full or targeted run gets a pointer.
    if run_kind in ("full", "targeted"):
        add_to_dvc(out_path)

    summary = summarise(rows, len(recipes), pending=pending_count,
                        resumed=resumed_count)
    write_manifest(manifest_path, manifest_document("complete", summary, {
        "prompt_tokens": totals["prompt_tokens"],
        "output_tokens": totals["output_tokens"],
        "calls": totals["calls"],
        "retries": totals["retries"],
    }, failures))

    logger.info("wrote %d descriptions to %s", len(rows), out_path)
    print(f"descriptions: {summary['descriptions_written']}  "
          f"resumed: {resumed_count}  failed: {len(failures)}  "
          f"over budget: {summary['over_budget']}  "
          f"rewritten: {summary['rewritten_for_budget']}")
    tokens = _stats([row["token_count"] for row in rows])
    if tokens:
        print(f"tokens: min {tokens['min']}  mean {tokens['mean']}  "
              f"median {tokens['median']}  max {tokens['max']}")
    if failures:
        print(f"failures: {len(failures)} (listed in {manifest_path})")
    return 0
