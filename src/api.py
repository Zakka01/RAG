from fastapi import FastAPI
from src.models.web_models import UserSearchRequest, UserAnswerRequest
from src.pipeline import Pipeline


app = FastAPI()
pipeline = Pipeline()


@app.get("/health")
def health():
    return {"status": "Perfectly Runnning"}


@app.post("/search")
def search(user_request: UserSearchRequest):
    try:
        pipeline.index(max_chunk_size=user_request.max_chunk_size,
                    semantic=user_request.hybrid)

        top_docs =pipeline.search(query=user_request.query,
                        k=user_request.k,
                        hybrid=user_request.hybrid)
    except Exception as e:
        print(f"ERROR: {e}")

    return {"Top_docs": top_docs}


@app.post("/answer")
def answer(user_request: UserAnswerRequest):
    try:
        answer = pipeline.answer(query=user_request.query,
                        k=user_request.k)
    except Exception as e:
        print(f"ERROR: {e}")

    return {"answer": answer}
