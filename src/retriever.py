from pathlib import Path
import json
import bm25s
from tqdm import tqdm
from .chunker import ChunkText
from .models import MinimalSource, MinimalSearchResults, RagDataset, StudentSearchResults


def prompt(context, question):
    return f"""Answer the question using only the sources below.
Give a direct, concise answer.
Include the exact name, value, or command when the question asks for one.
Do not repeat the question.
If the sources do not provide enough information, respond only:
"I don't know based on the provided sources."

Sources:
{context}

Question: {question}
Answer:
"""


def context_from_sources(sources):
    context = ""
    for n, source in enumerate(sources, start=1):
        text = Path(source.file_path).read_text(encoding="utf-8")
        start = source.first_character_index
        end = source.last_character_index
        context += f"Source {n}: {source.file_path}\n"
        context += text[start:end]
        context += "\n\n"
    
    return context


def load_index():
    save_dir = Path("data/processed/")
    with (save_dir / "chunks.json").open("r") as file:
        chunks = json.load(file)
    bm25 = bm25s.BM25.load(str(save_dir / "bm25"))

    return chunks, bm25


def load_search(question, bm25, chunks, k):
    tokenized_question = ChunkText.tokenize(question)
    ids, _ = bm25.retrieve([tokenized_question], k=min(k, len(chunks)), show_progress=False)
    top_indexes = ids[0]
    sources = []
    for index in top_indexes:
        sources.append(
            MinimalSource.model_validate(chunks[index]["source"])
        )
    context = context_from_sources(sources)

    return context, sources


def retrieve(question, k):
    chunks, bm25 = load_index()
    return load_search(question, bm25, chunks, k)


def search(question, k=5):
    cache_path = Path("data/processed/query_cache.json")
    cache = []

    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as file:
            cache = json.load(file)

    sources = None
    for entry in cache:
        if entry["question"] == question and entry["k"] == k:
            sources = [MinimalSource.model_validate(source) for source in entry["retrieved_sources"]]
            break

    if sources is None:
        chunks, bm25 = load_index()
        _, sources = load_search(question, bm25, chunks, k)
        print("BM25 IS RELOADED")
        cache.append({"question": question, "k": k, "retrieved_sources": [source.model_dump() for source in sources]})
        with open(cache_path, "w", encoding="utf-8") as file:
            json.dump(cache, file, indent=2, ensure_ascii=False)

    # for n, source in enumerate(sources, start=1):
    #     print(f"Source {n}:")
    #     print(f"file_path: {source.file_path}")
    #     print(f"first_character_index: {source.first_character_index}")
    #     print(f"last_character_index: {source.last_character_index}")
    #     print()


def search_dataset(dataset_path, k, save_directory):
    dataset = RagDataset.model_validate_json(Path(dataset_path).read_text())

    chunks, bm25 = load_index()
    search_results = []
    for item in tqdm(dataset.rag_questions, desc="Searching"):
        _, sources = load_search(item.question, bm25, chunks, k)
        result = MinimalSearchResults(question_id=item.question_id, question=item.question, retrieved_sources=sources)
        search_results.append(result)

    results = StudentSearchResults(search_results=search_results, k=k)
    save_dir = Path(save_directory)
    save_dir.mkdir(parents=True, exist_ok=True)
    output_path = save_dir / Path(dataset_path).name
    output_path.write_text(results.model_dump_json(indent=2), encoding="utf-8")

    print(f"Saved student_search_results to {output_path}")
