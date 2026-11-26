
from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=1000
    )


class SourceResponse(BaseModel):
    source_id: int
    document: str
    page: int | None = None
    content: str
    retrieval_distance: float


class QuestionResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceResponse]
