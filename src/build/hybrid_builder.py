from pathlib import Path

from .base_builder import BaseBuilder, _log_dataset_identity

from .encoder import Encoder
from .indexer import Indexer
from .tokenizer import Tokenizer
from .bm25indexer import BM25Indexer
from ..domain.chunker import chunk_recipes

from ..core.config import BASE_CONFIG_FILE, PATHS_CONFIG_FILE, stage_config
from ..snapshot.paths import SnapshotPaths
from ..snapshot.lifecycle import finalise_snapshot
from ..snapshot.chunk_sets import (
    save_chunk_sets,
    load_chunk_sets,
    save_encoded_chunk_sets,
    save_tokenized_chunk_sets,
    load_encoded_chunk_sets,
    load_tokenized_chunk_sets,
)
from ..snapshot.indices import (
    save_indexed_chunk_sets,
    save_bm25_index_chunk_sets,
)


class HybridBuilder(BaseBuilder):
    def chunk(self, paths: SnapshotPaths, recipes_path):
        _log_dataset_identity("chunk", paths, recipes_path)
        config = stage_config("chunk")
        chunk_sets = chunk_recipes(
            strategy="hybrid",
            recipes_path=recipes_path,
            descriptions_path=Path(
                config.get(PATHS_CONFIG_FILE, "data.recipe_descriptions")
            ),
        )

        save_chunk_sets(
            chunk_sets=chunk_sets,
            save_path=paths.chunks,
        )

    def transform(self, paths: SnapshotPaths):
        _log_dataset_identity("transform", paths)
        chunk_sets = load_chunk_sets(
            save_path=paths.chunks,
        )

        sparse = [cs for cs in chunk_sets if cs.name == "sparse"]
        dense = [cs for cs in chunk_sets if cs.name == "dense"]

        # tokenize sparse group
        tokenizer = Tokenizer()
        tokenized_chunk_sets = tokenizer.transform(sparse)

        # encode dense group
        config = stage_config("transform")
        encoder = Encoder(
            model_id=config.get(BASE_CONFIG_FILE, "encoder.model_id"),
            batch_size=config.get(BASE_CONFIG_FILE, "encoder.batch_size"),
            normalize_embeddings=config.get(BASE_CONFIG_FILE, "encoder.normalize_embeddings"),
            document_max_seq_length=config.get(
                BASE_CONFIG_FILE, "encoder.document_max_seq_length"
            ),
        )
        encoded_chunk_sets = encoder.encode_chunks(dense)

        save_tokenized_chunk_sets(
            tokenized_chunk_sets=tokenized_chunk_sets,
            save_path=paths.transformed_chunks,
        )
        save_encoded_chunk_sets(
            encoded_chunk_sets=encoded_chunk_sets,
            save_path=paths.transformed_chunks,
        )

    def index(self, paths: SnapshotPaths):
        _log_dataset_identity("index", paths)
        tokenized_chunk_sets = load_tokenized_chunk_sets(
            save_path=paths.transformed_chunks,
        )
        encoded_chunk_sets = load_encoded_chunk_sets(
            save_path=paths.transformed_chunks,
        )

        # index sparse
        indexer = BM25Indexer()
        bm25_index = indexer.build(tokenized_chunk_sets[0])

        # index dense
        config = stage_config("index")
        indexer = Indexer(
            index_type=config.get(BASE_CONFIG_FILE, "indexer.type"),
            dimension=config.get(BASE_CONFIG_FILE, "indexer.dimension"),
        )
        indexed_chunks_sets = indexer.index_embeddings(encoded_chunk_sets)

        save_bm25_index_chunk_sets(
            bm25_index_chunk_sets=bm25_index,
            save_path=paths.index,
        )
        save_indexed_chunk_sets(
            indexed_chunk_sets=indexed_chunks_sets,
            save_path=paths.index,
        )

    def seal_snapshot(self, paths: SnapshotPaths, registry_file) -> str:
        # TODO: add checks (e.g. ensure all stages produced expected outputs).
        return finalise_snapshot(
            staging_paths=paths,
            registry_file=registry_file,
        )
