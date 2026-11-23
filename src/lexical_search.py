import tantivy
from pathlib import Path
from uuid import uuid4
from .chunker import ChunkText
from typing import Any


def register_tokenizer(index: tantivy.Index) -> None:
    """Register the whitespace analyzer used for preprocessed tokens.

    Args:
        index: Tantivy index where custom_tokens will be registered.

    Returns:
        None.
    """
    tokenizer = tantivy.TextAnalyzerBuilder(
        tantivy.Tokenizer.whitespace()
    ).build()

    index.register_tokenizer("custom_tokens", tokenizer)


def create_schema() -> tantivy.Schema:
    """Define the fields used to index and identify chunks.

    Chunk IDs and file paths are stored and indexed as exact values.
    Content and searchable path text are indexed using custom_tokens,
    but their original values are not stored in Tantivy.

    Returns:
        Schema containing chunk_id, file_path, content, and path_text.
    """
    builder = tantivy.SchemaBuilder()

    builder.add_text_field("chunk_id", stored=True, tokenizer_name="raw")
    builder.add_text_field("file_path", stored=True, tokenizer_name="raw")
    builder.add_text_field("content", stored=False,
                           tokenizer_name="custom_tokens")
    builder.add_text_field("path_text", stored=False,
                           tokenizer_name="custom_tokens")

    return builder.build()


def create_index(save_dir: str | Path) -> tantivy.Index:
    """Create or reuse a disk-backed lexical index.

    Registers the custom tokenizer before returning the index.

    Args:
        save_dir: Directory containing the Tantivy index.

    Returns:
        Tantivy index configured with the chunk schema and tokenizer.

    Raises:
        OSError: If the index directory cannot be created.
    """
    index_path = Path(save_dir)
    index_path.mkdir(parents=True, exist_ok=True)
    schema = create_schema()
    index = tantivy.Index(schema, path=str(index_path))
    register_tokenizer(index)

    return index


def add_chunks(
        index: tantivy.Index,
        chunks: list[dict[str, Any]],
        removed_paths: list[Path] | None = None,
        rebuild: bool = False) -> None:
    """Add chunks and remove outdated documents from the lexical index.

    Assigns a new UUID to each supplied chunk, updating its chunk_id
    in place. Tokenizes chunk content and file paths before indexing.
    Commits the changes and waits for background merging to finish.

    Args:
        index: Tantivy index to update.
        chunks: New chunks containing text and source dictionaries.
        removed_paths: File paths whose existing documents should be
            deleted. Ignored when rebuild is True.
        rebuild: Whether to delete all existing documents before adding
            the supplied chunks.

    Returns:
        None.

    Raises:
        KeyError: If a chunk lacks text, source, or source.file_path.
    """
    writer = index.writer()

    if rebuild:
        writer.delete_all_documents()
    elif removed_paths:
        for path in removed_paths:
            writer.delete_documents_by_term("file_path", str(path))
    for chunk in chunks:
        chunk_id = str(uuid4())
        chunk["chunk_id"] = chunk_id

        file_path = chunk["source"]["file_path"]
        content_tokens = ChunkText.tokenize(chunk["text"])
        path_tokens = ChunkText.tokenize(file_path)
        document = tantivy.Document(chunk_id=chunk_id,
                                    file_path=chunk["source"]["file_path"],
                                    content=" ".join(content_tokens),
                                    path_text=" ".join(path_tokens))
        writer.add_document(document)

    writer.commit()
    writer.wait_merging_threads()


def search_index(index: tantivy.Index, question: str, k: int) -> list[str]:
    """Retrieve chunk IDs ranked by content and file-path matches.

    Tokenizes the question and combines optional term queries for
    content and path_text. Path-query scores are multiplied by 0.8.

    Args:
        index: Tantivy index to search.
        question: Nonempty search question.
        k: Maximum number of matching chunks to return.

    Returns:
        Chunk IDs ordered by descending search score. Returns an empty
        list if tokenization produces no tokens or no documents match.

    Raises:
        ValueError: If question is not a string, contains only whitespace,
            or k is not a positive integer.
    """
    if not isinstance(question, str):
        raise ValueError("query must be a str")
    if not question.strip():
        raise ValueError("query cannot be empty")
    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer")

    tokens = ChunkText.tokenize(question)
    if not tokens:
        return []

    subqueries = []
    for token in tokens:
        content_query = tantivy.Query.term_query(
            index.schema, "content", token)
        path_query = tantivy.Query.term_query(index.schema, "path_text", token)
        path_query = tantivy.Query.boost_query(path_query, 0.8)
        subqueries.append((tantivy.Occur.Should, content_query))
        subqueries.append((tantivy.Occur.Should, path_query))
    query = tantivy.Query.boolean_query(subqueries)
    searcher = index.searcher()
    results = searcher.search(query, limit=k)

    chunk_ids = []
    for _, address in results.hits:
        document = searcher.doc(address)
        chunk_ids.append(document["chunk_id"][0])

    return chunk_ids
