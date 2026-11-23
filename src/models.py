from pydantic import BaseModel, Field
import uuid
from typing import List


class MinimalSource(BaseModel):
    """Identify a source passage within a file.

    Attributes:
        file_path: Path to the source file.
        first_character_index: Start character offset, inclusive.
        last_character_index: End character offset, exclusive.
    """
    file_path: str
    first_character_index: int
    last_character_index: int


class MinimalSearchResults(BaseModel):
    """Store retrieved sources for one question.

    Attributes:
        question_id: Identifier of the original question.
        question: Question text.
        retrieved_sources: Retrieved passages in ranked order.
    """
    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class StudentSearchResults(BaseModel):
    """Collect retrieval results for a dataset.

    Attributes:
        search_results: Retrieval results for individual questions.
        k: Requested maximum number of sources per question.
    """
    search_results: List[MinimalSearchResults]
    k: int


class UnansweredQuestion(BaseModel):
    """Represent a question without a reference answer.

    Attributes:
        question_id: Question identifier. Defaults to a generated UUID
            string when omitted.
        question: Question text.
    """
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Represent a question with a reference answer and supporting sources.

    Attributes:
        question_id: Question identifier inherited from UnansweredQuestion.
        question: Question text inherited from UnansweredQuestion.
        sources: Reference passages supporting the expected answer.
        answer: Reference answer text.
    """
    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Collect questions used by the RAG pipeline.

    Attributes:
        rag_questions: Questions with or without reference answers
            and supporting sources.
    """
    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalAnswer(MinimalSearchResults):
    """Store a generated answer alongside its retrieval results.

    Attributes:
        question_id: Original question identifier.
        question: Question text.
        retrieved_sources: Ranked passages supplied for answer generation.
        answer: Generated answer text.
    """
    answer: str


class StudentSearchResultsAndAnswer(BaseModel):
    """Collect generated answers and retrieved sources for a dataset.

    Attributes:
        search_results: Questions, retrieved sources, and generated answers.
        k: Requested maximum number of sources per question.
    """
    search_results: List[MinimalAnswer]
    k: int
