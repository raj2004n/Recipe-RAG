import logging
import os
import threading

from ..domain.types import RetrievalResult
from .retriever import Retriever
from ..build.encoder import Encoder
from ..build.indexer import Indexer
from .prompt_builder import PromptBuilder
from .generator import Generator
from transformers import AutoTokenizer
from ..snapshot import Snapshot

logger = logging.getLogger(__name__)


class DensePipeline:
    ALLOWED_STRATEGIES = ("dense",)

    def __init__(self, snapshot: Snapshot):
        if snapshot.retrieval_strategy not in self.ALLOWED_STRATEGIES:
            raise ValueError(
                f"DensePipeline requires retrieval_strategy in "
                f"{self.ALLOWED_STRATEGIES}, got "
                f"{snapshot.retrieval_strategy!r}"
            )

        # lets load_generator read generator config later
        self._snapshot = snapshot

        encoder_model = os.environ.get(
            "RECIPE_RAG_ENCODER_MODEL",
            snapshot.base_config["encoder"]["model_id"],
        )
        encoder = Encoder(
            model_id=encoder_model,
            batch_size=snapshot.base_config["encoder"]["batch_size"],
            normalize_embeddings=snapshot.base_config["encoder"]["normalize_embeddings"],
            query_max_seq_length=snapshot.base_config["encoder"].get(
                "query_max_seq_length"
            ),
            document_max_seq_length=snapshot.base_config["encoder"].get(
                "document_max_seq_length"
            ),
        )

        indexer = Indexer(
            index_type=snapshot.base_config["indexer"]["type"],
            dimension=snapshot.base_config["indexer"]["dimension"],
            score_threshold=snapshot.base_config["retriever"]["score_threshold"],
        )
        # IndexedChunkSet.chunks was populated by load_snapshot, so the
        # indexer has everything it needs to resolve hits.
        indexer.set_indexed_sets(snapshot.indexed_chunk_sets)

        self.retriever = Retriever(
            encoder=encoder,
            indexer=indexer,
            top_k=snapshot.base_config["retriever"]["top_k"],
        )
        logger.info("encoder model=%s", encoder_model)

        # load the tokenizer once and share it with both PromptBuilder
        self.tokenizer = AutoTokenizer.from_pretrained(
            snapshot.base_config["generator"]["model_id"]
        )

        self.prompt_builder = PromptBuilder(
            tokenizer=self.tokenizer,
            max_context_tokens=snapshot.prompts_config["settings"]["max_context_tokens"],
            prompt_templates=snapshot.prompts_config["template"]
        )

        self.generator = None
        # Reentrant so query can hold it while load_generator re-enters it.
        self._generation_lock = threading.RLock()


    def load_generator(self) -> Generator:
        """Lazily construct and cache the Generator from snapshot config"""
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


    def query(self, query: str, k: int = 3):
        """Full RAG query: retrieve + generate"""
        results = self.retriever.retrieve(query, k)

        # build_prompt returns (system, user) for chat-template generation
        system_prompt, user_prompt = self.prompt_builder.build_prompt(
            query, retrieval_results=results
        )

        # generate answer (loads the model on first call, cached afterwards)
        with self._generation_lock:
            answer = self.load_generator().generate(system_prompt, user_prompt)

        return {
            "query": query,
            "answer": answer,
            "prompt_used": (system_prompt, user_prompt),
        }


    def debug_query(self, query: str, k: int = 3) -> tuple[list[RetrievalResult], str, tuple[str, str]]:
        results = self.retriever.retrieve(query, k)

        prompts = self.prompt_builder.build_prompt(
            query, retrieval_results=results
        )

        return results, "", prompts