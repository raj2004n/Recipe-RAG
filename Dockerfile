FROM python:3.12-slim AS builder

WORKDIR /build
COPY requirements/base.txt requirements/serve.txt requirements/

ENV PIP_INDEX_URL=https://download.pytorch.org/whl/cu124 \
    PIP_EXTRA_INDEX_URL=https://pypi.org/simple \
    PIP_NO_CACHE_DIR=1

RUN python3 -m venv /opt/venv
RUN . /opt/venv/bin/activate && pip install -r requirements/serve.txt

FROM python:3.12-slim AS runtime

ENV PATH=/opt/venv/bin:$PATH \
    HF_HOME=/models \
    PYTHONUNBUFFERED=1
WORKDIR /app

# gcc and libc6-dev are run-time needs: flash-linear-attention's triton
# imports compile a small C shim on first use. libgomp1 is needed by faiss.
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev libgomp1 && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv

# configs read at import and for the descriptions path
COPY configs/base_config.yaml configs/paths_config.yaml configs/prompts_config.yaml ./configs/

# LoRA adapter only; the Hugging Face base models are fetched at run time
COPY artifacts/student/qwen3.5-0.8b_lora_r16_20260919_1757/epoch_02 ./artifacts/student/qwen3.5-0.8b_lora_r16_20260919_1757/epoch_02

# the dataset the registry pins and the descriptions the union reranker reads
COPY data/processed/cleaned_recipes.json ./data/processed/cleaned_recipes.json
COPY data/descriptions/recipe_descriptions_20261024.jsonl ./data/descriptions/recipe_descriptions_20261024.jsonl

# the app loads the registry's serve target, which currently names this folder
ARG SNAPSHOT=hybrid_20261224_1524_0
COPY snapshots/$SNAPSHOT/metadata.json ./snapshots/$SNAPSHOT/
COPY snapshots/$SNAPSHOT/configs/base_config.yaml snapshots/$SNAPSHOT/configs/prompts_config.yaml ./snapshots/$SNAPSHOT/configs/
COPY snapshots/$SNAPSHOT/chunks/chunk_sets.json ./snapshots/$SNAPSHOT/chunks/
COPY snapshots/$SNAPSHOT/index/indexed_chunk_sets.json snapshots/$SNAPSHOT/index/index_0.faiss snapshots/$SNAPSHOT/index/bm25_index_chunk_sets.json ./snapshots/$SNAPSHOT/index/
COPY snapshots/registry.json ./snapshots/registry.json

# app code
COPY src/serve/__init__.py src/serve/app.py src/serve/auth.py src/serve/errors.py src/serve/parser.py ./src/serve/
COPY src/serve/routes/__init__.py src/serve/routes/health.py src/serve/routes/info.py src/serve/routes/query.py src/serve/routes/ui.py ./src/serve/routes/

COPY src/runtime/__init__.py src/runtime/dense_pipeline.py src/runtime/hybrid_pipeline.py src/runtime/retriever.py src/runtime/bm25retriever.py src/runtime/fuser.py src/runtime/reranker.py src/runtime/prompt_builder.py src/runtime/generator.py ./src/runtime/

COPY src/snapshot/__init__.py src/snapshot/loader.py src/snapshot/paths.py src/snapshot/registry.py src/snapshot/indices.py src/snapshot/chunk_sets.py src/snapshot/types.py ./src/snapshot/
COPY src/snapshot/datasets/__init__.py src/snapshot/datasets/resolver.py ./src/snapshot/datasets/

COPY src/domain/__init__.py src/domain/types.py src/domain/chunker.py src/domain/source_block.py ./src/domain/

COPY src/core/__init__.py src/core/config.py src/core/utils.py src/core/checksum.py ./src/core/

COPY src/build/__init__.py src/build/encoder.py src/build/indexer.py src/build/tokenizer.py ./src/build/

COPY src/pairs/__init__.py src/pairs/manifest.py src/pairs/student_prompt.py ./src/pairs/

# static UI assets last: UI edits rebuild only this layer
COPY src/serve/static ./src/serve/static

EXPOSE 8000
CMD ["uvicorn", "src.serve.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
