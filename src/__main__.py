from .chunker import ChunkText
from pathlib import Path
import json
import pickle


try:
    chunker = ChunkText()
    chunked_texts = chunker.split_texts()
    bm25 = chunker.build_bm25(chunked_texts)

    save_dir = Path("data/processed/")
    save_dir.mkdir(parents=True, exist_ok=True)

    chunks = []
    for i, text in enumerate(chunked_texts):
        chunks.append({
            "text": text,
            "source": chunker.sources[i].model_dump()
        })
    with (save_dir / "chunks.json").open("w") as file:
        json.dump(chunks, file, indent=2) # ensure_ascii=False

    question = "What is the main configuration object that is passed around in vLLM's class hierarchy?"

    tokenized_question = question.lower().split()
    scores = bm25.get_scores(tokenized_question)
    top_indexes = scores.argsort()[::-1][:5]
    for index in top_indexes:
        print(f"Chunk {index}: {scores[index]}")
        print(chunker.sources[index])
        print(chunked_texts[index])
        print()
        print("=====================")
        print()

    # for i, score in enumerate(scores):
    #     print(f"Chunk {i}: {score}")


except ValueError as e:
    print(f"Error: {e}")
