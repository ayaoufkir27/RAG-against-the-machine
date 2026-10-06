from .chunker import ChunkText
from pathlib import Path
import pickle
import json


def index(max_chunk_size=2000, save_dir="data/processed/", input_directory="data/raw/vllm-0.10.1"):
    try:
        save_dir = Path(save_dir)
        chunker = ChunkText(directory=Path(input_directory),chunk_size=max_chunk_size)
        chunked_texts = chunker.split_texts()
        bm25 = chunker.build_bm25(chunked_texts)

        save_dir.mkdir(parents=True, exist_ok=True)

        with (save_dir / "bm25.pkl").open("wb") as file:
            pickle.dump(bm25, file)
        chunks = []
        for i, text in enumerate(chunked_texts):
            chunks.append({
                "text": text,
                "source": chunker.sources[i].model_dump()
            })
        with (save_dir / "chunks.json").open("w") as file:
            json.dump(chunks, file, indent=2, ensure_ascii=False)

    except ValueError as e:
        print(f"Error: {e}")
