from pathlib import Path
import json
from .models import MinimalSource
import numpy as np
from sentence_transformers import SentenceTransformer
import tantivy
from typing import Any
from numpy.typing import NDArray
from .lexical_search import search_index, register_tokenizer


def contribution(rank: int) -> float:
    """Calculate a chunk's reciprocal rank fusion contribution.

    Args:
        rank: Position in a ranked list, starting at 1.

    Returns:
        Reciprocal rank score calculated as 1 / (60 + rank).
    """
    return 1 / (60 + rank)


def rrf(bm25_list: list[int], semantic_list: list[int], k: int) -> list[int]:
    """Combine lexical and semantic rankings using reciprocal rank fusion.

    Adds contributions for chunks appearing in both lists, then sorts
    chunks by their combined scores.

    Args:
        bm25_list: Chunk positions ordered by lexical relevance.
        semantic_list: Chunk positions ordered by semantic relevance.
        k: Maximum number of chunk positions to return.

    Returns:
        Chunk positions ordered by descending combined score.
    """
    total = {}
    for rank, chunk in enumerate(bm25_list, 1):
        total[chunk] = contribution(rank)

    for rank, chunk in enumerate(semantic_list, 1):
        previous_score = total.get(chunk, 0)
        total[chunk] = previous_score + contribution(rank)

    total_indexes = sorted(total, key=lambda chunk: total[chunk], reverse=True)
    return total_indexes[:k]


def context_from_sources(sources: list[MinimalSource]) -> str:
    """Read source passages and assemble the answer-generation context.

    Args:
        sources: Ordered source locations containing file paths and
            character offsets.

    Returns:
        Source passages labeled with their numbers and file paths.
        Returns an empty string if no sources are supplied.

    Raises:
        OSError: If a source file cannot be read.
        UnicodeDecodeError: If a source file is not valid UTF-8.
    """
    context = ""
    for n, source in enumerate(sources, start=1):
        text = Path(source.file_path).read_text(encoding="utf-8")
        start = source.first_character_index
        end = source.last_character_index
        context += f"Source {n}: {source.file_path}\n"
        context += text[start:end]
        context += "\n\n"

    return context


def load_index() -> tuple[list[dict[str, Any]], tantivy.Index]:
    """Load saved chunks and the Tantivy lexical index.

    Reads from data/processed/ and registers the custom tokenizer
    on the loaded index.

    Returns:
        A tuple containing the chunk dictionaries and lexical index.

    Raises:
        OSError: If the chunks file cannot be read.
        ValueError: If the chunks file contains invalid JSON.
        UnicodeDecodeError: If the chunks file is not valid UTF-8.
    """
    save_dir = Path("data/processed/")
    with (save_dir / "chunks.json").open("r", encoding="utf-8") as file:
        chunks = json.load(file)
    lexical_index = tantivy.Index.open(str(save_dir / "tantivy"))
    register_tokenizer(lexical_index)

    return chunks, lexical_index


def load_search(question: str,
                lexical_index: tantivy.Index,
                chunks: list[dict[str, object]],
                k: int) -> list[int]:
    """Run lexical retrieval and map chunk IDs to list positions.

    Args:
        question: Search question.
        lexical_index: Loaded Tantivy index.
        chunks: Chunk dictionaries containing their stored chunk IDs.
        k: Maximum number of matching chunks to retrieve.

    Returns:
        Positions in chunks, ordered by descending lexical search score.

    Raises:
        ValueError: If the question or k is invalid.
        KeyError: If a chunk lacks its ID or a retrieved ID is missing
            from chunks.
    """
    chunk_ids = search_index(lexical_index, question, k)

    positions = {}
    for position, chunk in enumerate(chunks):
        positions[chunk["chunk_id"]] = position

    top_indexes = []
    for chunk_id in chunk_ids:
        top_indexes.append(positions[chunk_id])

    return top_indexes


def retrieve(question: str,
             k: int,
             chunks: list[dict[str, object]] | None = None,
             bm25: tantivy.Index | None = None,
             method: str = "bm25",
             embeddings: NDArray[np.float32] | None = None,
             model: SentenceTransformer | None = None):
    """Retrieve ranked sources and assemble their text into context.

    Reuses cached results matching the question, k, and method.
    Loads required resources when they are not supplied and saves
    newly retrieved sources to the query cache.

    Hybrid retrieval combines lexical and semantic rankings using RRF.
    Each ranking supplies up to max(k, 7) candidates, limited by the
    number of available chunks.

    Args:
        question: Nonempty question to search for.
        k: Maximum number of sources to return.
        chunks: Preloaded chunk dictionaries, or None to load from disk.
        bm25: Preloaded Tantivy lexical index, or None to load when needed.
        method: Retrieval method: bm25, semantic, or hybrid.
        embeddings: Normalized chunk embeddings in the same order as
            chunks, or None to load when needed.
        model: SentenceTransformer used to encode the question, or None
            to load the default CPU embedding model when needed.

    Returns:
        A tuple containing the formatted context and ranked sources.
        Lexical retrieval may return fewer than k matching sources.

    Raises:
        ValueError: If inputs are invalid, no chunks are available,
            k exceeds the chunk count on an uncached request,
            embeddings and chunks have different lengths, or saved
            data fails decoding or validation.
        OSError: If required files cannot be read or the cache cannot
            be written.
        UnicodeDecodeError: If an input text file is not valid UTF-8.
        KeyError: If saved data lacks required fields or a retrieved
            chunk ID is missing from chunks.
        RuntimeError: If embedding model loading or execution fails.
    """
    if not isinstance(question, str):
        raise ValueError("query must be a str")
    if not question.strip():
        raise ValueError("query cannot be empty")
    if type(k) is not int or k <= 0:
        raise ValueError("k must be an integer greater than 0")
    if method not in {"bm25", "semantic", "hybrid"}:
        raise ValueError("method must be bm25, semantic or hybrid")

    save_dir = Path("data/processed/")
    cache_path = Path("data/processed/query_cache.json")
    cache = []

    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as file:
            cache = json.load(file)

    for entry in cache:
        if (
            entry["question"] == question
            and entry["k"] == k
            and entry.get("method") == method
        ):
            sources = [MinimalSource.model_validate(source)
                       for source in entry["retrieved_sources"]]
            return context_from_sources(sources), sources
    if chunks is None:
        with open(save_dir / "chunks.json", "r", encoding="utf-8") as file:
            chunks = json.load(file)
    if not chunks:
        raise ValueError("No chunks available. Rebuild the index.")
    if k > len(chunks):
        print(f"Warning: requested {k} sources, "
              f"but the index contains only {len(chunks)} chunks."
              f" searching up to {len(chunks)}\n")

    top_chunks = k
    if method == "hybrid":
        top_chunks = max(k, 7)
    top_chunks = min(top_chunks, len(chunks))

    if method in {"bm25", "hybrid"}:
        if bm25 is None:
            bm25 = tantivy.Index.open(str(save_dir / "tantivy"))
            register_tokenizer(bm25)
        bm25_indexes = load_search(question, bm25, chunks, top_chunks)
    if method in {"semantic", "hybrid"}:
        if embeddings is None:
            embeddings = np.load(save_dir / "embeddings.npy")
        if len(embeddings) != len(chunks):
            raise ValueError("embeddings and chunks do not match. "
                             "rebuild index.")
        if model is None:
            model = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2",
                device="cpu")
        question_embedding = model.encode(
            question, normalize_embeddings=True, show_progress_bar=False)
        scores = embeddings @ question_embedding
        semantic_indexes = [int(index)
                            for index in scores.argsort()[::-1][:top_chunks]]
    if method == "bm25":
        top_indexes = bm25_indexes
    elif method == "semantic":
        top_indexes = semantic_indexes
    else:
        top_indexes = rrf(bm25_indexes, semantic_indexes, k)

    sources = []
    for index in top_indexes:
        sources.append(MinimalSource.model_validate(chunks[index]["source"]))
    context = context_from_sources(sources)

    cache.append({"question": question,
                  "k": k, "method": method,
                  "retrieved_sources": [source.model_dump()
                                        for source in sources]})
    with open(cache_path, "w", encoding="utf-8") as file:
        json.dump(cache, file, indent=2, ensure_ascii=False)

    return context, sources
