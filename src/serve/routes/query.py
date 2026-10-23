from pydantic import BaseModel, Field

from fastapi import APIRouter, Depends, Request

from ..auth import require_role

router = APIRouter()


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The user's question.")


class QueryResponse(BaseModel):
    query: str
    answer: str


@router.post(
    "/query",
    response_model=QueryResponse,
    dependencies=[Depends(require_role("public"))],
)
def query(request: Request, body: QueryRequest) -> QueryResponse:
    pipeline = request.app.state.pipeline
    cfg = pipeline._snapshot.base_config

    # Hybrid serves whole recipes after dedupe, so its window is the prompt
    # budget's final_top_k. Dense serves chunk hits, so it keeps retriever.top_k.
    if pipeline._snapshot.retrieval_strategy == "hybrid":
        k = cfg["hybrid"]["prompt"]["final_top_k"]
    else:
        k = cfg["retriever"].get("top_k", 3)

    result = pipeline.query(body.query, k=k)
    return QueryResponse(query=result["query"], answer=result["answer"])
