from .chunker import ChunkText
from pathlib import Path
import json
from sentence_transformers import SentenceTransformer
import numpy as np


def corpus_status(corpus: Path,
                  max_chunk_size: int
                  ) -> dict[str, int | dict[str, int]]:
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


def vector_index(chunked_texts: list[str], save_dir: Path) -> None:
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                                device="cpu")
    embeddings = model.encode(
        chunked_texts, normalize_embeddings=True, show_progress_bar=True)
    np.save(save_dir / "embeddings.npy", embeddings)


def index(max_chunk_size: int, method: str = "bm25") -> None:
    try:
        if type(max_chunk_size) is not int:
            raise ValueError("max_chunk_size must be an integer")
        if method not in {"bm25", "semantic", "hybrid"}:
            raise ValueError("method must be bm25, semantic or hybrid")
        corpus_dir = Path("data/raw/")
        save_dir = Path("data/processed/")
        metadata_path = save_dir / "index_metadata.json"
        status = corpus_status(corpus_dir, max_chunk_size)

        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as file:
                previous_status = json.load(file)

            if (
                previous_status == status
                and (save_dir / "bm25").is_dir()
                and (save_dir / "chunks.json").is_file()
                and (method == "bm25"
                     or (save_dir / "embeddings.npy").is_file())
            ):
                print("Reusing saved index.")
                return

        chunker = ChunkText(directory=corpus_dir, chunk_size=max_chunk_size)
        chunked_texts = chunker.split_texts()
        bm25 = chunker.build_bm25(chunked_texts)

        save_dir.mkdir(parents=True, exist_ok=True)

        metadata_path.unlink(missing_ok=True)
        (save_dir / "query_cache.json").unlink(missing_ok=True)
        (save_dir / "embeddings.npy").unlink(missing_ok=True)
        bm25.save(str(save_dir / "bm25"))
        if method in {"semantic", "hybrid"}:
            vector_index(chunked_texts, save_dir)

        chunks = []
        for i, text in enumerate(chunked_texts):
            chunks.append({
                "text": text,
                "source": chunker.sources[i].model_dump()
            })
        with (save_dir / "chunks.json").open("w") as file:
            json.dump(chunks, file, indent=2, ensure_ascii=False)
        with open(metadata_path, "w", encoding="utf-8") as file:
            json.dump(status, file, indent=2)

        print(f"Ingestion complete! Indices saved under {save_dir}")
    except ValueError as e:
        print(f"Error: {e}")
