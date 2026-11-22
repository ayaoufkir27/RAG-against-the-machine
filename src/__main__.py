from .indexer import index
from .search import search, cli_search_dataset
from .generate import answer, cli_answer_dataset
from .evaluate import evaluate
from .api import run_api
import fire
import time
import sys


if __name__ == "__main__":
    start = time.time()
    try:
        fire.Fire({
            "index": index,
            "search": search,
            "search_dataset": cli_search_dataset,
            "answer": answer,
            "answer_dataset": cli_answer_dataset,
            "evaluate": evaluate,
            "api": run_api
        })
    except FileNotFoundError as e:
        print(f"Error: file not found: {e.filename}")
        sys.exit(1)
    except ValueError as e:
        print(f"Error: {e}")
    except OSError as e:
        print(f"Error: file operation failed: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit()
    except Exception as e:
        print(f"Error: {e}")
        sys.exit()
    end = time.time()
    print(end - start)
