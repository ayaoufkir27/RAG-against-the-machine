from fastapi import FastAPI, Query, HTTPException
from .retriever import retrieve
from .generate import answer, answer_dataset
from .search import search_dataset
from pathlib import Path
from .models import MinimalSource
from typing import Literal


app = FastAPI(title="RAG against the machine")
Method = Literal["bm25", "semantic", "hybrid"]


@app.post("/search")
def api_search(question: str,
               k: int = Query(gt=0),
               method: Method = "bm25") -> dict[str, list[MinimalSource]]:
    try:
        _, sources = retrieve(question, k, method=method)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"sources": sources}


@app.get("/answer")
def api_answer(question: str,
               k: int = Query(gt=0),
               method: Method = "bm25") -> dict[str, str | None]:
    result = answer(question, k, method=method)
    return {
        "result": result
    }


@app.post("/search_dataset")
def api_search_dataset(dataset_path: str,
                       k: int = Query(gt=0),
                       save_directory: str = (
                           "data/output/search_results/UnansweredQuestions"),
                       method: Method = "bm25") -> dict[str, Path | None]:
    try:
        output_path = search_dataset(dataset_path, k,
                                 save_directory, method=method)
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"output_path": output_path}


@app.post("/answer_dataset")
def api_answer_dataset(student_search_results_path: str,
                       save_directory: str) -> dict[str, Path]:
    try:
        output_path = answer_dataset(student_search_results_path, save_directory)
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"output_path": output_path}
