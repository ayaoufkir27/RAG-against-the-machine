from .chunker import ChunkText
from pathlib import Path
import json
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import Any
from .lexical_search import create_index, add_chunks


def corpus_status(corpus: Path, max_chunk_size: int) -> dict[str, Any]:
    """Collect modification timestamps for supported corpus files.

    Args:
        corpus: Root directory to scan recursively for Python, Markdown,
            and text files.
        max_chunk_size: Chunk size to include in the saved configuration.

    Returns:
        A dictionary containing max_chunk_size and a files dictionary
        mapping relative file paths to modification times in nanoseconds.

    Raises:
        ValueError: If the corpus directory does not exist.
        OSError: If file metadata cannot be accessed.
    """
    files = {}

    if not corpus.is_dir():
        raise ValueError(f"corpus directoy not found: {corpus}")
    for file in corpus.rglob("*"):
        if not file.is_file():
            continue
        if file.suffix not in {".py", ".txt", ".md"}:
            continue
        stats = file.stat()
        relative_path = file.relative_to(corpus).as_posix()
        files[relative_path] = stats.st_mtime_ns

    return {
        "max_chunk_size": max_chunk_size,
        "files": files
    }


def check_files_status(
        previous_files: dict[str, int],
        current_files: dict[str, int]
        ) -> tuple[list[str], list[str], list[str]]:
    """Identify changed, added, and deleted corpus files.

    Args:
        previous_files: Previously saved relative paths and modification
            timestamps.
        current_files: Current relative paths and modification timestamps.

    Returns:
        Three lists of relative paths: changed files, added files,
        and deleted files, in that order.
    """
    changed_files = []
    added_files = []
    deleted_files = []

    for path, timestamp in current_files.items():
        if path not in previous_files:
            added_files.append(path)
        elif timestamp != previous_files[path]:
            changed_files.append(path)

    for path, timestamp in previous_files.items():
        if path not in current_files:
            deleted_files.append(path)

    return changed_files, added_files, deleted_files


def vector_index(chunked_texts: list[str], save_dir: Path) -> None:
    """Generate normalized chunk embeddings and save them to disk.

    Uses all-MiniLM-L6-v2 on the CPU. Embedding rows follow the order
    of the supplied chunk texts.

    Args:
        chunked_texts: Chunk texts to encode.
        save_dir: Existing directory where embeddings.npy will be saved.

    Returns:
        None.

    Raises:
        OSError: If model files cannot be loaded or embeddings cannot
            be saved.
        RuntimeError: If model loading or encoding fails.
    """
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                                device="cpu")
    embeddings = model.encode(chunked_texts,
                              normalize_embeddings=True,
                              show_progress_bar=True)
    np.save(save_dir / "embeddings.npy", embeddings)


def index(max_chunk_size: int = 2000, method: str = "bm25") -> None:
    """Build or update retrieval indexes from data/raw/.

    Saves chunks, a Tantivy lexical index, and corpus metadata under
    data/processed/. Semantic and hybrid methods also create embeddings.

    Reuses unchanged chunks when saved metadata and indexes permit an
    incremental update. Replaces chunks from changed files, adds new
    files, and removes deleted files. Reuses matching embedding rows
    when available.

    Clears cached query results when updating the index. Returns early
    when no files changed and the required indexes already exist.

    Args:
        max_chunk_size: Maximum chunk size in characters, between 1
            and 2000. Defaults to 2000.
        method: Retrieval method: bm25, semantic, or hybrid.
            A lexical index is maintained for every method.

    Returns:
        None. Prints whether the saved index was reused or updated.

    Raises:
        ValueError: If arguments are invalid, the corpus is missing,
            no chunks are available, or saved data cannot be decoded.
        OSError: If required files cannot be accessed or saved.
        UnicodeDecodeError: If an input text file is not valid UTF-8.
        RuntimeError: If model execution or index writing fails.
    """
    if type(max_chunk_size) is not int:
        raise ValueError("max_chunk_size must be an integer")
    if method not in {"bm25", "semantic", "hybrid"}:
        raise ValueError("method must be bm25, semantic or hybrid")

    corpus_dir = Path("data/raw/")
    save_dir = Path("data/processed/")
    metadata_path = save_dir / "index_metadata.json"
    chunks_path = save_dir / "chunks.json"
    lexical_path = save_dir / "tantivy"
    embeddings_path = save_dir / "embeddings.npy"

    chunker = ChunkText(directory=corpus_dir, chunk_size=max_chunk_size)
    status = corpus_status(corpus_dir, max_chunk_size)
    needs_vectors = method in {"semantic", "hybrid"}

    files_to_split = None
    chunks = []
    old_chunks = []
    kept_indexes = []
    removed_paths = []

    if (
        metadata_path.is_file()
        and chunks_path.is_file()
        and (lexical_path / "meta.json").is_file()
    ):
        with open(metadata_path, "r", encoding="utf-8") as file:
            previous_status = json.load(file)

        if previous_status["max_chunk_size"] == max_chunk_size:
            changed, added, deleted = check_files_status(
                previous_status["files"], status["files"])

            if (
                not changed and not added and not deleted
                and (not needs_vectors or embeddings_path.is_file())
            ):
                print("Reusing saved index.")
                return

            with chunks_path.open("r", encoding="utf-8") as file:
                old_chunks = json.load(file)

            remove_paths = set(changed + deleted)
            removed_paths = [corpus_dir / path for path in remove_paths]
            for i, chunk in enumerate(old_chunks):
                path = Path(chunk["source"]["file_path"])
                relative_path = path.relative_to(corpus_dir).as_posix()

                if relative_path not in remove_paths:
                    chunks.append(chunk)
                    kept_indexes.append(i)

            files_to_split = [corpus_dir / path for path in changed + added]

    new_texts = chunker.split_texts(files_to_split)
    new_chunks = []
    for i, text in enumerate(new_texts):
        new_chunks.append({
            "text": text,
            "source": chunker.sources[i].model_dump()
        })
    chunks.extend(new_chunks)
    all_texts = [chunk["text"] for chunk in chunks]
    if not chunks:
        raise ValueError("no chunks available to index")

    save_dir.mkdir(parents=True, exist_ok=True)
    metadata_path.unlink(missing_ok=True)
    (save_dir / "query_cache.json").unlink(missing_ok=True)

    if needs_vectors:
        if files_to_split is None or not embeddings_path.is_file():
            vector_index(all_texts, save_dir)
        else:
            old_vectors = np.load(embeddings_path)
            if len(old_vectors) != len(old_chunks):
                vector_index(all_texts, save_dir)
            else:
                vectors = old_vectors[kept_indexes]

                if new_texts:
                    model = SentenceTransformer(
                        "sentence-transformers/all-MiniLM-L6-v2",
                        device="cpu")
                    new_vectors = model.encode(
                        new_texts, normalize_embeddings=True,
                        show_progress_bar=True)
                    vectors = np.concatenate([vectors, new_vectors], axis=0)
                np.save(embeddings_path, vectors)
    else:
        embeddings_path.unlink(missing_ok=True)

    lexical_index = create_index(lexical_path)
    add_chunks(lexical_index, new_chunks, removed_paths=removed_paths,
               rebuild=files_to_split is None)
    with chunks_path.open("w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=2, ensure_ascii=False)
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(status, file, indent=2)

    print(f"Ingestion complete! Indices saved under {save_dir}")
