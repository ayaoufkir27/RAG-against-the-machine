from .chunker import ChunkText
from pathlib import Path
import json
from sentence_transformers import SentenceTransformer
import numpy as np
from .lexical_search import create_index, add_chunks


def corpus_status(corpus, max_chunk_size):
    files = {}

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


def check_files_status(previous_files, current_files):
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


def vector_index(chunked_texts, save_dir):
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    embeddings = model.encode(chunked_texts, normalize_embeddings=True, show_progress_bar=True)
    np.save(save_dir / "embeddings.npy", embeddings)


def index(max_chunk_size=2000, method="bm25"):
    try:
        if type(max_chunk_size) is not int:
            raise ValueError("max_chunk_size must be an integer")
        if method not in {"bm25", "semantic", "hybrid"}:
            raise ValueError("method must be bm25, semantic or hybrid")

        corpus_dir = Path("data/raw/vllm-0.10.1")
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

        if metadata_path.is_file() and chunks_path.is_file() and (lexical_path / "meta.json").is_file():
            with open(metadata_path, "r", encoding="utf-8") as file:
                previous_status = json.load(file)

            if previous_status["max_chunk_size"] == max_chunk_size:
                changed, added, deleted = check_files_status(previous_status["files"], status["files"])

                if not changed and not added and not deleted and (not needs_vectors or embeddings_path.is_file()):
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
        # bm25 = chunker.build_bm25(all_texts)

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
                        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
                        new_vectors = model.encode(new_texts, normalize_embeddings=True, show_progress_bar=True)
                        vectors = np.concatenate([vectors, new_vectors], axis=0)
                    np.save(embeddings_path, vectors)
        else:
            embeddings_path.unlink(missing_ok=True)

        # bm25.save(str(lexical_path))
        lexical_index = create_index(lexical_path)
        add_chunks(lexical_index, new_chunks, removed_paths=removed_paths, rebuild=files_to_split is None)
        with chunks_path.open("w", encoding="utf-8") as file:
            json.dump(chunks, file, indent=2, ensure_ascii=False)
        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(status, file, indent=2)

        print(f"Ingestion complete! Indices saved under {save_dir}")
    except ValueError as e:
        print(f"Error: {e}")
