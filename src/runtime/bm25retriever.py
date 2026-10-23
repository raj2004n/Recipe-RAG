from ..snapshot.types import BM25IndexedChunkSet
from ..build.tokenizer import Tokenizer
from ..domain.types import RetrievalResult

class BM25Retriever:
    def __init__(
        self,
        indexed_chunk_set: BM25IndexedChunkSet,
        tokenizer: Tokenizer,
        top_k: int = 10,
    ):
        self.indexed_chunk_set = indexed_chunk_set
        self.tokenizer = tokenizer
        self.top_k = top_k

    def retrieve(self, query: str, k: int | None = None) -> list[RetrievalResult]:
        """Return the top-k BM25 hits for the query.

        The call site can override the candidate depth; when it does not,
        the retriever uses the depth it was constructed with.
        """
        k = self.top_k if k is None else k
        query_tokens = self.tokenizer.tokenize(query)

        scores = self.indexed_chunk_set.index.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )

        results = []

        for idx in ranked_indices[:k]:
            score = scores[idx]

            if score <= 0:
                continue

            chunk = self.indexed_chunk_set.tokenized_chunks[idx].chunk

            results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=float(score),
                )
            )

        return results