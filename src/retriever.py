from pathlib import Path
import json
import pickle
from .chunker import ChunkText


def prompt(context, question):
    return f"""Answer the question using only the sources below.
If the sources do not contain the answer say no.
Sources:\n{context}
Question: {question}
Answer:
"""


def build_context(chunks, top_indexes):
    context = ""
    for n, index in enumerate(top_indexes, start=1):
        source = chunks[index]["source"]
        text = chunks[index]["text"]

        context += f"Source {n}: {source['file_path']}\n"
        context += text
        context += "\n\n"

    return context # tempo to print


def search(question, k=3, index_dir="data/processed/"):
    save_dir = Path(index_dir)
    with (save_dir / "chunks.json").open("r") as file:
        chunks = json.load(file)
    with (save_dir / "bm25.pkl").open("rb") as file:
        bm25 = pickle.load(file)

    tokenized_question = ChunkText.tokenize(question)
    scores = bm25.get_scores(tokenized_question)
    top_indexes = scores.argsort()[::-1][:k]
    # for index in top_indexes:
    #     print(f"Chunk {index}: {scores[index]}")
    #     print(chunks[index]["source"])
    #     print(chunks[index]["text"])
    #     print("=====================")

    context = build_context(chunks, top_indexes)
    print(context)

