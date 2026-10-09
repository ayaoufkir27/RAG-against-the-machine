from pathlib import Path
import json
import pickle
from .chunker import ChunkText
from .models import MinimalSource, MinimalSearchResults, StudentSearchResults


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

    return context


def search(question, k=3):
    save_dir = Path("data/processed/")
    with (save_dir / "chunks.json").open("r") as file:
        chunks = json.load(file)
    with (save_dir / "bm25.pkl").open("rb") as file:
        bm25 = pickle.load(file)

    tokenized_question = ChunkText.tokenize(question)
    scores = bm25.get_scores(tokenized_question)
    top_indexes = scores.argsort()[::-1][:k]
    # shit needs to be fixed
    # sources = []
    # for index in top_indexes:
    #     sources.append(
    #         MinimalSource.model_validate(chunks[index]["sources"])
    #     )

    # results = MinimalSearchResults(
    #     question_id=question.question_id,
    #     question=question,
    #     retrieved_sources=sources
    # )
    context = build_context(chunks, top_indexes)
    # for index in top_indexes:
    #     print(f"Chunk {index}: {scores[index]}")
    #     print(chunks[index]["source"])
    #     print(chunks[index]["text"])
    #     print("=====================")

    return context # , results
