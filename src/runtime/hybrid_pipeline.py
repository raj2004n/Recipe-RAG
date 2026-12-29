import json
import logging
import os
import threading
from pathlib import Path

from ..build.encoder import Encoder
from ..build.indexer import Indexer
from .retriever import Retriever
from .bm25retriever import BM25Retriever
from ..build.tokenizer import Tokenizer
from ..domain.types import FusedChunk
from .fuser import ChunkFuser
from .reranker import CrossEncoderReranker
from .prompt_builder import PromptBuilder
from .generator import Generator
from transformers import AutoTokenizer
from ..snapshot import Snapshot

logger = logging.getLogger(__name__)


class HybridPipeline:
    ALLOWED_STRATEGIES = ("hybrid",)

    def __init__(
        self,
        snapshot: Snapshot,
        recipes: list[dict] | None = None,
        recipes_path: str | None = None,
        descriptions_path: str | None = None,
    ):
        if snapshot.retrieval_strategy not in self.ALLOWED_STRATEGIES:
            raise ValueError(
                f"HybridPipeline requires retrieval_strategy in "
                f"{self.ALLOWED_STRATEGIES}, got "
                f"{snapshot.retrieval_strategy!r}"
            )
        if recipes is None and recipes_path is None:
            raise ValueError(
                "HybridPipeline needs either `recipes` or `recipes_path`."
            )

        self._snapshot = snapshot

        cfg = snapshot.base_config
        hybrid_cfg = cfg["hybrid"]

        # dense retriever
        encoder_model = os.environ.get(
            "RECIPE_RAG_ENCODER_MODEL", cfg["encoder"]["model_id"]
        )
        encoder = Encoder(
            model_id=encoder_model,
            batch_size=cfg["encoder"]["batch_size"],
            normalize_embeddings=cfg["encoder"]["normalize_embeddings"],
            query_max_seq_length=cfg["encoder"].get("query_max_seq_length"),
            document_max_seq_length=cfg["encoder"].get("document_max_seq_length"),
        )
        # The dense cutoff is a serving decision for the dense-only pipeline.
        # Applied here it would drop dense candidates before fusion, so the
        # hybrid receives the full dense ranking and lets the reranker decide.
        indexer = Indexer(
            index_type=cfg["indexer"]["type"],
            dimension=cfg["indexer"]["dimension"],
            score_threshold=None,
        )
        indexer.set_indexed_sets(snapshot.indexed_chunk_sets)
        self.dense_retriever = Retriever(
            encoder=encoder,
            indexer=indexer,
            top_k=hybrid_cfg["retrieval"]["top_k_dense"],
        )
        logger.info("encoder model=%s", encoder_model)

        # sparse retriever
        if not snapshot.bm25_indexed_chunk_sets:
            raise RuntimeError(
                "HybridPipeline expected bm25_indexed_chunk_sets on the "
                "snapshot; none found. Did you build with strategy='hybrid'?"
            )
        self.bm25_retriever = BM25Retriever(
            indexed_chunk_set=snapshot.bm25_indexed_chunk_sets[0],
            tokenizer=Tokenizer(),
            top_k=hybrid_cfg["retrieval"]["top_k_sparse"],
        )

        # fuse and rerank
        fusion_cfg = hybrid_cfg["fusion"]
        self.fusion_strategy = fusion_cfg["strategy"]
        if self.fusion_strategy == "union":
            # The union is taken over recipe rankings, so there is no chunk-level
            # fuser to build.
            self.fuser = None
        else:
            self.fuser = ChunkFuser(
                strategy=self.fusion_strategy,
                rrf_k=fusion_cfg.get("rrf_k", 60),
                weight_dense=fusion_cfg.get("weight_dense", 1.0),
                weight_sparse=fusion_cfg.get("weight_sparse", 1.0),
            )
        reranker_model = os.environ.get(
            "RECIPE_RAG_RERANKER_MODEL", hybrid_cfg["reranker"]["model_id"]
        )
        self.reranker = CrossEncoderReranker(
            model_id=reranker_model,
            max_length=hybrid_cfg["reranker"]["max_length"],
            batch_size=hybrid_cfg["reranker"].get("batch_size", 32),
        )
        logger.info("reranker model=%s", reranker_model)
        self._rerank_top_n = hybrid_cfg["reranker"]["top_n"]
        self._final_top_k = hybrid_cfg["prompt"]["final_top_k"]

        # create recipes index
        self.recipes_by_id: dict[int, dict] = {}

        if recipes is not None:
            self.recipes_by_id = {r["recipe_id"]: r for r in recipes}
        elif recipes_path is not None:
            with open(recipes_path) as f:
                loaded = json.load(f)
            self.recipes_by_id = {r["recipe_id"]: r for r in loaded}

        # descriptions are only needed when the reranker reads them
        self._description_by_recipe_id = (
            _load_descriptions(descriptions_path)
            if descriptions_path is not None and self.fusion_strategy == "union"
            else {}
        )
        self._rerank_text_by_recipe_id = (
            {
                recipe_id: _rerank_text(
                    self._description_by_recipe_id.get(recipe_id)
                )
                for recipe_id in self.recipes_by_id
            }
            if self.fusion_strategy == "union"
            else {}
        )

        # tokenizer, shared with prompt builder
        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg["generator"]["model_id"],
        )

        self.prompt_builder = PromptBuilder(
            tokenizer=self.tokenizer,
            max_context_tokens=snapshot.prompts_config["settings"]["max_context_tokens"],
            prompt_templates=snapshot.prompts_config["template"],
        )

        self.generator: Generator | None = None
        # Reentrant so query can hold it while load_generator re-enters it.
        self._generation_lock = threading.RLock()


    def load_generator(self) -> Generator:
        """Lazy Generator, cached after first call."""
        with self._generation_lock:
            if self.generator is None:
                gen_cfg = self._snapshot.base_config["generator"]
                self.generator = Generator(
                    model_id=gen_cfg["model_id"],
                    max_input_tokens=gen_cfg["max_input_tokens"],
                    max_new_tokens=gen_cfg["max_new_tokens"],
                    truncation=gen_cfg["truncation"],
                    return_tensors=gen_cfg["return_tensors"],
                    adapter_path=gen_cfg["adapter_path"],
                    tokenizer=self.tokenizer,
                )
            return self.generator


    def query(self, query: str, k: int | None = None) -> dict:
        """Full RAG query: fuse, rerank, fetch recipe, prompt, generate.

        The default window is the configured `final_top_k`, the number of
        whole recipes the prompt is built from after dedupe.
        """
        k = self._final_top_k if k is None else k
        if self.fusion_strategy == "union":
            ranked = self.ranked_recipes(query, top_n=self._rerank_top_n)
            recipes = [self.recipes_by_id[rid] for rid, _ in ranked][:k]
            fused_top = [
                {"recipe_id": rid, "rerank_score": score}
                for rid, score in ranked[:k]
            ]
        else:
            fused = self.fuser.fuse(
                dense=self.dense_retriever.retrieve(query),
                sparse=self.bm25_retriever.retrieve(query),
            )
            reranked = self.reranker.rerank(
                query, fused, top_n=self._rerank_top_n
            )
            recipes = self._fetch_recipes(reranked, k=k)
            fused_top = [
                {
                    "chunk_id": fc.chunk.chunk_id,
                    "recipe_id": fc.chunk.recipe_id,
                    "fused_score": fc.fused_score,
                    "sources": list(fc.sources),
                }
                for fc in reranked[:k]
            ]

        system, user = self.prompt_builder.build_prompt_from_recipes(
            query=query,
            recipes=recipes,
        )
        with self._generation_lock:
            answer = self.load_generator().generate(system, user)

        return {
            "query": query,
            "answer": answer,
            "prompt_used": (system, user),
            "fused_top": fused_top,
        }


    def debug_query(self, query: str, k: int | None = None) -> tuple[list[dict], str, tuple[str, str]]:
        """Retrieval-only split: fuse, rerank, and resolve chunks to whole recipes.

        Mirrors DensePipeline.debug_query: it runs the full retrieval path but
        stops before generation. Returns the deduped recipes the generator
        would see, in rank order, plus the prompt that would be built from
        them. The window defaults to `final_top_k` and is capped by the
        reranker's top_n, so a k larger than that returns at most that many
        recipes.
        """
        k = self._final_top_k if k is None else k
        if self.fusion_strategy == "union":
            ranked = self.ranked_recipes(query, top_n=self._rerank_top_n)
            recipes = [self.recipes_by_id[rid] for rid, _ in ranked][:k]
        else:
            fused = self.fuser.fuse(
                dense=self.dense_retriever.retrieve(query),
                sparse=self.bm25_retriever.retrieve(query),
            )
            reranked = self.reranker.rerank(
                query, fused, top_n=self._rerank_top_n
            )
            recipes = self._fetch_recipes(reranked, k=k)

        prompts = self.prompt_builder.build_prompt_from_recipes(
            query=query,
            recipes=recipes,
        )

        return recipes, "", prompts


    def recipe_candidates(self, query: str) -> list[int]:
        """The dense and sparse recipe rankings joined, dense first, deduped."""
        seen: set[int] = set()
        out: list[int] = []

        for result in (
            *self.dense_retriever.retrieve(query),
            *self.bm25_retriever.retrieve(query),
        ):
            recipe_id = result.chunk.recipe_id
            if recipe_id in seen:
                continue
            seen.add(recipe_id)
            out.append(recipe_id)

        return out


    def ranked_recipes(
        self,
        query: str,
        top_n: int | None = None,
    ) -> list[tuple[int, float]]:
        """Cross-encoder scores the recipe union, best score first."""
        top_n = self._rerank_top_n if top_n is None else top_n
        recipe_ids = [
            recipe_id
            for recipe_id in self.recipe_candidates(query)
            if recipe_id in self._rerank_text_by_recipe_id
        ]
        return self.reranker.rerank_recipes(
            query,
            recipe_ids,
            [
                self._rerank_text_by_recipe_id[recipe_id]
                for recipe_id in recipe_ids
            ],
            top_n=top_n,
        )


    def _fetch_recipes(
        self,
        reranked: list[FusedChunk],
        k: int,
    ) -> list[dict]:
        """Helper method to resolve chunks back to whole recipes.

        Dedupe by `recipe_id`,a recipe can have multiple chunks (ing, it, info)
        Keep first-seen order
        """
        seen: set[int] = set()
        out: list[dict] = []

        for fc in reranked:
            recipe_id = fc.chunk.recipe_id
            if recipe_id in seen:
                continue
            recipe = self.recipes_by_id.get(recipe_id)
            if recipe is None:
                continue
            seen.add(recipe_id)
            out.append(recipe)
            if len(out) >= k:
                break

        return out


def _load_descriptions(path: str | Path) -> dict[int, str]:
    """Recipe id to description text from the description jsonl."""
    descriptions: dict[int, str] = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            descriptions[row["recipe_id"]] = row["description"]
    return descriptions


def _rerank_text(description: str | None) -> str:
    """The recipe's description, or an empty string when it has none."""
    return description or ""
