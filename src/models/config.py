import uuid
from pydantic import BaseModel, Field


class IndexConfig(BaseModel):
    max_chunk_size: int = Field(default=2000, gt=0, le=2000)


class SearchParams(BaseModel):
    query: str = Field(..., min_length=1, strip_whitespace=True)
    top_k: int = Field(..., gt=0)


class MinimalSource(BaseModel):
    file_path: str
    first_character_index: int
    last_character_index: int


class MinimalSearchResults(BaseModel):
    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class StudentSearchResults(BaseModel):
    search_results: list[MinimalSearchResults]
    k: int




class UnansweredQuestion(BaseModel):
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str

class AnsweredQuestion(UnansweredQuestion):
    sources: list[MinimalSource]
    answer: str


class MinimalAnswer(MinimalSearchResults):
    answer: str


class StudentSearchResultsAndAnswer(BaseModel):
    search_results: list[MinimalAnswer]
    k: int


class RagDataset(BaseModel):
    rag_questions: list[AnsweredQuestion | UnansweredQuestion]