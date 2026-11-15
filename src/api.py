from fastapi import FastAPI, Query
from .retriever import retrieve
from .generate import answer, answer_dataset
from .search import search_dataset


app = FastAPI(title="RAG against the machine")


@app.get("/search")
def api_search(question: str, k: int = Query(gt=0), method: str = "bm25"):
    _, sources = retrieve(question, k, method=method)
    return {"sources": sources}


@app.get("/answer")
def api_answer(question: str, k: int = Query(gt=0), method: str = "bm25"):
    result = answer(question, k, method=method)
    return {
        "result": result
    }


@app.post("/search_dataset")
def api_search_dataset(dataset_path: str,
                       k: int = Query(gt=0),
                       save_directory: str = (
                           "data/output/search_results/UnansweredQuestions"),
                       method: str = "bm25"):
    output_path = search_dataset(dataset_path, k,
                                 save_directory, method=method)
    return {"output_path": output_path}


@app.post("/answer_dataset")
def api_answer_dataset(student_search_results_path: str, save_directory: str):
    output_path = answer_dataset(student_search_results_path, save_directory)
    return {"output_path": output_path}
