from pathlib import Path
import json
import bm25s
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


def search(question, k=5):
    save_dir = Path("data/processed/")
    with (save_dir / "chunks.json").open("r") as file:
        chunks = json.load(file)
    bm25 = bm25s.BM25.load(str(save_dir / "bm25"))

    tokenized_question = ChunkText.tokenize(question)
    ids, scores = bm25.retrieve([tokenized_question], k=min(k, len(chunks)), show_progress=False) # change scores to _ if not used
    top_indexes = ids[0]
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
