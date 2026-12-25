from pydantic import BaseModel, Field

class UserSearchRequest(BaseModel):
    max_chunk_size: int
    query: str = Field(...)
    k: int = Field(default=5, ge=1, le=10)
    hybrid: str = Field(default="false")


class UserAnswerRequest(BaseModel):
    query: str = Field(...)
    k: int = Field(default=5, ge=1, le=10)
