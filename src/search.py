from pathlib import Path
import json
import numpy as np
from tqdm import tqdm  # type: ignore[import-untyped]
from sentence_transformers import SentenceTransformer
from .retriever import retrieve, load_index
from .models import RagDataset, MinimalSearchResults, StudentSearchResults
from pydantic import ValidationError


def search(question: str, k: int, method: str = "bm25") -> None:
    try:
        if not isinstance(question, str):
            raise ValueError("query should be a string")
        if not question.strip():
            raise ValueError("query cannot be empty")
        _, sources = retrieve(question, k, method=method)
        for n, source in enumerate(sources, start=1):
            print(f"Source {n}:")
            print(f"file_path: {source.file_path}")
            print(f"first_character_index: {source.first_character_index}")
            print(f"last_character_index: {source.last_character_index}")
            print()
    except FileNotFoundError:
        print("Error: a data/processed/ file is missing. "
              "try building the index")
    except ValueError as e:
        print(f"Error: {e}")
    # except json error


def search_dataset(dataset_path: str,
                   k: int, save_directory: str,
                   method: str = "bm25"
                   ) -> Path | None:
    try:
        if type(k) is not int or k <= 0:
            raise ValueError("k must be greater than 0")
        dataset = RagDataset.model_validate_json(
            Path(dataset_path).read_text())
        index_dir = Path("data/processed/")
        bm25 = None
        embeddings = None
        model = None

        if method not in {"bm25", "semantic", "hybrid"}:
            raise ValueError("method must be bm25, semantic or hybrid")
        if method in {"bm25", "hybrid"}:
            chunks, bm25 = load_index()
        else:
            with open(index_dir / "chunks.json", "r",
                      encoding="utf-8") as file:
                chunks = json.load(file)
        if method in {"semantic", "hybrid"}:
            embeddings = np.load(index_dir / "embeddings.npy")
            model = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2", device="cpu")

        search_results = []
        for item in tqdm(dataset.rag_questions, desc="Searching"):
            _, sources = retrieve(
                item.question,
                k, chunks=chunks,
                bm25=bm25, method=method,
                embeddings=embeddings,
                model=model
            )
            result = MinimalSearchResults(
                question_id=item.question_id,
                question=item.question,
                retrieved_sources=sources
            )
            search_results.append(result)

        results = StudentSearchResults(search_results=search_results, k=k)
        save_dir = Path(save_directory)
        save_dir.mkdir(parents=True, exist_ok=True)
        output_path = save_dir / Path(dataset_path).name
        output_path.write_text(results.model_dump_json(indent=2),
                               encoding="utf-8")

        return output_path

    except ValidationError:
        print("Error: invalid json format in dataset_path")
        return None
    except ValueError as e:
        print(f"Error: {e}")
        return None
    except FileNotFoundError as e:
        print(f"Error: {e.args[1]}: '{e.filename}'")
        return None


def cli_search_dataset(dataset_path: str,
                       k: int,
                       save_directory: str,
                       method: str = "bm25"
                       ) -> None:
    output_path = search_dataset(
        dataset_path, k, save_directory, method=method)
    if output_path is None:
        return

    print(f"Saved {method} student_search_results to {output_path}")
