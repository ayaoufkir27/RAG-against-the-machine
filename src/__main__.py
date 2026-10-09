from .indexer import index
from .retriever import search
from .generate import answer
import fire


if __name__ == "__main__":
    fire.Fire({
        "index": index,
        "search": search,
        "answer": answer
    })
    # index()
    # search("How can you manually set the attention backend in vLLM?")
