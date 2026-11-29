from fastapi import FastAPI, Query, HTTPException
from typing import Literal
from .retriever import retrieve
from .generate import answer, answer_dataset
from .search import search_dataset
from .models import MinimalSource
from pathlib import Path
import webbrowser
import uvicorn


app = FastAPI(title="RAG against the machine")
Method = Literal["bm25", "semantic", "hybrid"]


@app.get("/search")
def api_search(question: str, k: int = Query(gt=0),
               method: Method = "bm25") -> dict[str, list[MinimalSource]]:
    """Retrieve sources relevant to a question.

    Args:
        question: The question to search for.
        k: Maximum number of sources to retrieve.
        method: Retrieval method: bm25, semantic, or hybrid.

    Returns:
        A dictionary containing the retrieved sources under "sources".

    Raises:
        HTTPException: If a required file is missing or an input is invalid.
    """
    try:
        _, sources = retrieve(question, k, method=method)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    return {"sources": sources}


@app.get("/answer")
def api_answer(question: str, k: int = Query(gt=0),
               method: Method = "bm25") -> dict[str, str]:
    """Generate an answer using retrieved sources.

    Args:
        question: The question to answer.
        k: Maximum number of sources to retrieve.
        method: Retrieval method: bm25, semantic, or hybrid.

    Returns:
        A dictionary containing the generated answer under "result".

    Raises:
        HTTPException: If a required file is missing, an input is invalid,
            or the operation produces no answer.
    """
    try:
        result = answer(question, k, method=method)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    if result is None:
        raise HTTPException(status_code=500,
                            detail="The operation failed to produce an answer")

    return {
        "result": result
    }


@app.post("/search_dataset")
def api_search_dataset(
        dataset_path: str = (
            "data/datasets/UnansweredQuestions/dataset_docs_public.json"),
        k: int = Query(gt=0),
        save_directory: str = (
            "data/output/search_results/UnansweredQuestions"),
        method: Method = "bm25") -> dict[str, Path]:

    """Retrieve sources for dataset questions and save the results.

    Args:
        dataset_path: Path to the input dataset JSON file.
        k: Maximum number of sources to retrieve per question.
        save_directory: Directory where the results will be saved.
        method: Retrieval method: bm25, semantic, or hybrid.

    Returns:
        A dictionary containing the saved results path under "output_path".

    Raises:
        HTTPException: If a required file is missing, an input is invalid,
            or the operation produces no output file.
    """
    try:
        output_path = search_dataset(dataset_path, k,
                                     save_directory, method=method)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e

    if output_path is None:
        raise HTTPException(
            status_code=500,
            detail="The operation failed to produce an output file."
        )

    return {"output_path": output_path}


@app.post("/answer_dataset")
def api_answer_dataset(student_search_results_path: str,
                       save_directory: str) -> dict[str, Path]:
    """Generate and save answers using previously retrieved sources.

    Args:
        student_search_results_path: Path to the search results JSON file.
        save_directory: Directory where the answers will be saved.

    Returns:
        A dictionary containing the saved answers path under "output_path".

    Raises:
        HTTPException: If a required file is missing, an input is invalid,
            or the operation produces no output file.
    """
    try:
        output_path = answer_dataset(student_search_results_path,
                                     save_directory)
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


def run_api() -> None:
    """Open the documentation in a browser and run the local API server.

    Returns:
        None.
    """
    webbrowser.open("http://127.0.0.1:8000/docs")
    uvicorn.run("src.api:app")
