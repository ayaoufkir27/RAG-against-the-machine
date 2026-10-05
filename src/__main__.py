from .indexer import index
from .retriever import search
import fire


if __name__ == "__main__":
    fire.Fire({
        "index": index,
        "search": search
    })
    # index()
    # search("How can you manually set the attention backend in vLLM?")
