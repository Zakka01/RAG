from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.pipeline import Pipeline


app = FastAPI()
pipeline = Pipeline()


class UserSearchRequest(BaseModel):
    max_chunk_size: int
    query: str = Field(...)
    k: int = Field(default=5, ge=1, le=10)
    hybrid: str = Field(default="false")


class UserAnswerRequest(BaseModel):
    query: str = Field(...)
    k: int = Field(default=5, ge=1, le=10)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "Runnning"}


@app.post("/search")
def search(user_request: UserSearchRequest) -> dict[str, list[dict]]:
    try:
        pipeline.index(max_chunk_size=user_request.max_chunk_size,
                       semantic=user_request.hybrid)

        top_docs = pipeline.search(query=user_request.query,
                                   k=user_request.k,
                                   hybrid=user_request.hybrid)
    except Exception as e:
        print(f"ERROR: {e}")

    return {"Top_docs": top_docs}


@app.post("/answer")
def answer(user_request: UserAnswerRequest) -> dict[str, str]:
    try:
        answer = pipeline.answer(query=user_request.query,
                                 k=user_request.k)
    except Exception as e:
        print(f"ERROR: {e}")

    return {"answer": answer}
