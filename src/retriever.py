from pathlib import Path
import json
import bm25s
from tqdm import tqdm
from .chunker import ChunkText
from .models import MinimalSource, MinimalSearchResults, RagDataset, StudentSearchResults
import numpy as np
from sentence_transformers import SentenceTransformer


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


def retrieve(question, k, chunks=None, bm25=None, semantic=False, embeddings=None, model=None):
    if k <= 0:
        raise ValueError("k must be greater than 0")
    save_dir = Path("data/processed/")
    cache_path = Path("data/processed/query_cache.json")
    cache = []

    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as file:
            cache = json.load(file)

    for entry in cache:
        if entry["question"] == question and entry["k"] == k and entry.get("semantic", False) == semantic:
            sources = [MinimalSource.model_validate(source) for source in entry["retrieved_sources"]]
            return context_from_sources(sources), sources
    if semantic:
        if chunks is None:
            with open(save_dir / "chunks.json", "r", encoding="utf-8") as file:
                chunks = json.load(file)
        if embeddings is None:
            embeddings = np.load(save_dir / "embeddings.npy")            
        if len(embeddings) != len(chunks):
            raise ValueError("embeddings and chunks do not match. rebuild index.")
        if model is None:
            model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        question_embedding = model.encode(question, normalize_embeddings=True, show_progress_bar=True)
        scores = embeddings @ question_embedding
        top_indexes = scores.argsort()[::-1][:k]
        sources = []
        for index in top_indexes:
            sources.append(MinimalSource.model_validate(chunks[index]["source"]))
        context = context_from_sources(sources)
    else:
        if chunks is None or bm25 is None:
            chunks, bm25 = load_index()
        context, sources = load_search(question, bm25, chunks, k)
    cache.append({"question": question, "k": k, "semantic": semantic,"retrieved_sources": [source.model_dump() for source in sources]})
    with open(cache_path, "w", encoding="utf-8") as file:
        json.dump(cache, file, indent=2, ensure_ascii=False)
    return context, sources


def search(question, k, semantic=False):
    try:
        _, sources = retrieve(question, k, semantic=semantic)
        for n, source in enumerate(sources, start=1):
            print(f"Source {n}:")
            print(f"file_path: {source.file_path}")
            print(f"first_character_index: {source.first_character_index}")
            print(f"last_character_index: {source.last_character_index}")
            print()
    except FileNotFoundError:
        print("Error: a data/processed/ file is missing. Try building the index")
    except ValueError as e:
        print(f"Error: {e}")


def search_dataset(dataset_path, k, save_directory, semantic=False):
    dataset = RagDataset.model_validate_json(Path(dataset_path).read_text())
    bm25 = None
    embeddings = None
    model = None

    if semantic:
        index_dir = Path("data/processed/")
        with open(index_dir / "chunks.json", "r", encoding="utf-8") as file:
            chunks = json.load(file)
        embeddings = np.load(index_dir / "embeddings.npy")
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    else:
        chunks, bm25 = load_index()

    search_results = []
    for item in tqdm(dataset.rag_questions, desc="Searching"):
        try:
            _, sources = retrieve(item.question, k, chunks=chunks, bm25=bm25, semantic=semantic, embeddings=embeddings, model=model)
        except ValueError as e:
            print(f"Error: {e}")
            return
        result = MinimalSearchResults(question_id=item.question_id, question=item.question, retrieved_sources=sources)
        search_results.append(result)

    results = StudentSearchResults(search_results=search_results, k=k)
    save_dir = Path(save_directory)
    save_dir.mkdir(parents=True, exist_ok=True)
    output_path = save_dir / Path(dataset_path).name
    output_path.write_text(results.model_dump_json(indent=2), encoding="utf-8")

    print(f"Saved student_search_results to {output_path}")
