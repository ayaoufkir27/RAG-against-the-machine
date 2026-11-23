from .indexer import index
from .search import search, cli_search_dataset
from .generate import answer, cli_answer_dataset
from .evaluate import evaluate
from .api import run_api
import fire  # type: ignore[import-untyped]
import sys


if __name__ == "__main__":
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
        sys.exit(1)
    except OSError as e:
        print(f"Error: file operation failed: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("Operation cancelled.")
        sys.exit(130)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
