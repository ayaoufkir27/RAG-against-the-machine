from .indexer import index
from .retriever import search, search_dataset
from .generate import answer, answer_dataset
from .evaluate import evaluate
import fire
import time


if __name__ == "__main__":
    start = time.time()
    fire.Fire({
        "index": index,
        "search": search,
        "search_dataset": search_dataset,
        "answer": answer,
        "answer_dataset": answer_dataset,
        "evaluate": evaluate
    })
    end = time.time()
    print(end - start)
