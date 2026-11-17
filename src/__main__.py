from .indexer import index
from .search import search, cli_search_dataset
from .generate import answer, cli_answer_dataset
from .evaluate import evaluate
import fire  # type: ignore[import-untyped]
import time


if __name__ == "__main__":
    start = time.time()
    fire.Fire({
        "index": index,
        "search": search,
        "search_dataset": cli_search_dataset,
        "answer": answer,
        "answer_dataset": cli_answer_dataset,
        "evaluate": evaluate
    })
    end = time.time()
    print(end - start)
