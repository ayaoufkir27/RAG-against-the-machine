from .chunker import ChunkText
from pathlib import Path
import json


def index(max_chunk_size=2000):
    try:
        save_dir = Path("data/processed/")
        chunker = ChunkText(directory=Path("data/raw/vllm-0.10.1"),chunk_size=max_chunk_size)
        chunked_texts = chunker.split_texts()
        bm25 = chunker.build_bm25(chunked_texts)

        save_dir.mkdir(parents=True, exist_ok=True)

        bm25.save(str(save_dir / "bm25"))
        chunks = []
        for i, text in enumerate(chunked_texts):
            chunks.append({
                "text": text,
                "source": chunker.sources[i].model_dump()
            })
        with (save_dir / "chunks.json").open("w") as file:
            json.dump(chunks, file, indent=2, ensure_ascii=False)
        (save_dir / "query_cache.json").unlink(missing_ok=True)

        print(f"Ingestion complete! Indices saved under {save_dir}")
    except ValueError as e:
        print(f"Error: {e}")
