from pathlib import Path
import json
import pickle
from .chunker import ChunkText


def search(question, k=3, index_dir="data/processed/"):
    save_dir = Path(index_dir)
    with (save_dir / "chunks.json").open("r") as file:
        chunks = json.load(file)
    with (save_dir / "bm25.pkl").open("rb") as file:
        bm25 = pickle.load(file)

    tokenized_question = ChunkText.tokenize(question)
    scores = bm25.get_scores(tokenized_question)
    top_indexes = scores.argsort()[::-1][:k]
    for index in top_indexes:
        print(f"Chunk {index}: {scores[index]}")
        print(chunks[index]["source"])
        print(chunks[index]["text"])
        print("=====================")
