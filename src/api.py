from fastapi import FastAPI, Query, HTTPException
from .retriever import retrieve
from .generate import answer, answer_dataset
from .search import search_dataset
from typing import Literal
import webbrowser
import uvicorn


app = FastAPI(title="RAG against the machine")
Method = Literal["bm25", "semantic", "hybrid"]


@app.get("/search")
def api_search(question: str, k: int = Query(gt=0), method: Method = "bm25"):
    try:
        _, sources = retrieve(question, k, method=method)
    except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"sources": sources}


@app.get("/answer")
def api_answer(question: str, k: int = Query(gt=0), method: Method = "bm25"):
    try:
        result = answer(question, k, method=method)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    if result is None:
        raise HTTPException(status_code=500, detail="The operation failed to produce an answer.")

    return {
        "result": result
    }


@app.post("/search_dataset")
def api_search_dataset(dataset_path: str,
                       k: int = Query(gt=0),
                       save_directory: str = (
                           "data/output/search_results/UnansweredQuestions"),
                       method: Method = "bm25"):
    try:
        output_path = search_dataset(dataset_path, k,
                                 save_directory, method=method)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    if output_path is None:
        raise HTTPException(
            status_code=500,
            detail="The operation failed to produce an output file."
        )

    return {"output_path": output_path}


@app.post("/answer_dataset")
def api_answer_dataset(student_search_results_path: str, save_directory: str):
    try:
        output_path = answer_dataset(student_search_results_path, save_directory)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    if output_path is None:
        raise HTTPException(
            status_code=500,
            detail="The operation failed to produce an output file."
        )
    return {"output_path": output_path}


def run_api():
    webbrowser.open("http://127.0.0.1:8000/docs")
    uvicorn.run("src.api:app", reload=True)
