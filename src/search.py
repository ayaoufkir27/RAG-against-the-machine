from pathlib import Path
import json
import numpy as np
from tqdm import tqdm  # type: ignore[import-untyped]
from sentence_transformers import SentenceTransformer
from .retriever import retrieve, load_index
from .models import RagDataset, MinimalSearchResults, StudentSearchResults


def search(question: str, k: int, method: str = "bm25") -> None:
    """Retrieve sources for a question and print their locations.

    Args:
        question: Nonempty question to search for.
        k: Maximum number of sources to retrieve.
        method: Retrieval method: bm25, semantic, or hybrid.

    Returns:
        None. Prints each source's file path and character offsets.

    Raises:
        ValueError: If inputs or saved retrieval data are invalid.
        OSError: If required files cannot be read or the query cache
            cannot be written.
        RuntimeError: If embedding model loading or execution fails.
    """
    _, sources = retrieve(question, k, method=method)
    if not sources:
        print("No matching sources found.")
        return
    for n, source in enumerate(sources, start=1):
        print(f"Source {n}:")
        print(f"file_path: {source.file_path}")
        print(f"first_character_index: {source.first_character_index}")
        print(f"last_character_index: {source.last_character_index}")
        print()


def search_dataset(dataset_path: str,
                   k: int, save_directory: str,
                   method: str = "bm25") -> Path:
    """Retrieve sources for dataset questions and save the results.

    Loads the resources required by the selected retrieval method once
    and reuses them across questions. Saves results as JSON using the
    input dataset's filename.

    Args:
        dataset_path: Path to a JSON dataset containing questions.
        k: Maximum number of sources to retrieve per question.
        save_directory: Directory where retrieval results will be saved.
            Created if it does not exist.
        method: Retrieval method: bm25, semantic, or hybrid.

    Returns:
        Path to the saved StudentSearchResults JSON file.

    Raises:
        ValueError: If arguments, dataset contents, or saved retrieval
            data are invalid, or retrieval fails validation.
        OSError: If required files cannot be read or output files
            cannot be written.
        RuntimeError: If embedding model loading or execution fails.
    """
    if not isinstance(dataset_path, str):
        raise ValueError("dataset_path must be a string")
    if not isinstance(save_directory, str):
        raise ValueError("save_directory must be a string")
    if type(k) is not int or k <= 0:
        raise ValueError("k must be an integer greater than 0")
    if method not in {"bm25", "semantic", "hybrid"}:
        raise ValueError("method must be bm25, semantic or hybrid")

    dataset = RagDataset.model_validate_json(Path(dataset_path).read_text())
    index_dir = Path("data/processed/")
    bm25 = None
    embeddings = None
    model = None

    if method in {"bm25", "hybrid"}:
        chunks, bm25 = load_index()
    else:
        with open(index_dir / "chunks.json", "r", encoding="utf-8") as file:
            chunks = json.load(file)
    if method in {"semantic", "hybrid"}:
        embeddings = np.load(index_dir / "embeddings.npy")
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                                    device="cpu")

    search_results = []
    for item in tqdm(dataset.rag_questions, desc="Searching"):
        _, sources = retrieve(item.question, k, chunks=chunks,
                              bm25=bm25, method=method,
                              embeddings=embeddings, model=model)
        result = MinimalSearchResults(question_id=item.question_id,
                                      question=item.question,
                                      retrieved_sources=sources)
        search_results.append(result)

    results = StudentSearchResults(search_results=search_results, k=k)
    save_dir = Path(save_directory)
    save_dir.mkdir(parents=True, exist_ok=True)
    output_path = save_dir / Path(dataset_path).name
    output_path.write_text(results.model_dump_json(indent=2), encoding="utf-8")

    return output_path


def cli_search_dataset(dataset_path: str,
                       k: int, save_directory: str,
                       method: str = "bm25") -> None:
    """Run dataset retrieval and print the saved results path.

    Args:
        dataset_path: Path to the questions dataset JSON file.
        k: Maximum number of sources to retrieve per question.
        save_directory: Directory where retrieval results will be saved.
        method: Retrieval method: bm25, semantic, or hybrid.

    Returns:
        None. Prints a success message after results are saved.

    Raises:
        ValueError: If arguments, dataset contents, or retrieval data
            are invalid.
        OSError: If required files cannot be read or output files
            cannot be written.
        RuntimeError: If embedding model loading or execution fails.
    """
    output_path = search_dataset(dataset_path, k,
                                 save_directory, method=method)
    print(f"Saved {method} student_search_results to {output_path}")
