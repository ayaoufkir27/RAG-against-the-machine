from .indexer import index
from .retriever import search, search_dataset
from .generate import answer
import fire
import time


if __name__ == "__main__":
    start = time.time()
    fire.Fire({
        "index": index,
        "search": search,
        "search_dataset": search_dataset,
        "answer": answer,
    })
    end = time.time()
    print(end - start)
    # index()
    # search("How can you manually set the attention backend in vLLM?")
