import tantivy
from pathlib import Path
from uuid import uuid4
from .chunker import ChunkText


def register_tokenizer(index):
    tokenizer = tantivy.TextAnalyzerBuilder(
        tantivy.Tokenizer.whitespace()
    ).build()

    index.register_tokenizer("custom_tokens", tokenizer)


def create_schema():
    builder = tantivy.SchemaBuilder()

    builder.add_text_field("chunk_id", stored=True, tokenizer_name="raw")
    builder.add_text_field("file_path", stored=True, tokenizer_name="raw")
    builder.add_text_field("content", stored=False, tokenizer_name="custom_tokens")

    return builder.build()


def create_index(save_dir):
    index_path = Path(save_dir)
    index_path.mkdir(parents=True, exist_ok=True)
    schema = create_schema()
    index = tantivy.Index(schema, path=str(index_path))
    register_tokenizer(index)

    return index


def add_chunks(index, chunks, removed_paths=None, rebuild=False):
    writer = index.writer()

    if rebuild:
        writer.delete_all_documents()
    elif removed_paths:
        for path in removed_paths:
            writer.delete_documents_by_term("file_path", str(path))
    for chunk in chunks:
        chunk_id = str(uuid4())
        chunk["chunk_id"] = chunk_id

        tokens = ChunkText.tokenize(chunk["text"])
        document = tantivy.Document(chunk_id=chunk_id, file_path=chunk["source"]["file_path"], content=" ".join(tokens))

        writer.add_document(document)

    writer.commit()
    writer.wait_merging_threads()


def search_index(index, question, k):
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
        term_query = tantivy.Query.term_query(index.schema, "content", token)
        subqueries.append((tantivy.Occur.Should, term_query))
    query = tantivy.Query.boolean_query(subqueries)
    searcher = index.searcher()
    results = searcher.search(query, limit=k)

    chunk_ids = []
    for score, address in results.hits:
        document = searcher.doc(address)
        chunk_ids.append(document["chunk_id"][0])

    return chunk_ids

