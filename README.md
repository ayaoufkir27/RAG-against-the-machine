*This project has been created as part of the 42 curriculum by ayoufkir.*

# RAG against the machine

## Description

RAG against the machine is a local Retrieval-Augmented Generation system for answering questions about the vLLM source code and documentation.

Instead of relying only on a language model's existing knowledge, the system searches a local corpus for relevant passages and supplies them to the model as context.

The project implements the following pipeline:

1. Read and split source files into chunks.
2. Build searchable indexes.
3. Retrieve relevant chunks for a question.
4. Generate an answer using the retrieved passages.
5. Evaluate retrieval quality against reference sources.

The default retrieval method is BM25, implemented through Tantivy. Semantic and hybrid retrieval are also supported.

Answer generation uses `Qwen/Qwen3-0.6B`.

## Features

- Python, Markdown, and plain-text document ingestion.
- Configurable chunk size, up to 2000 characters.
- BM25 lexical retrieval.
- Semantic retrieval using a lightweight CPU embedding model.
- Hybrid retrieval using Reciprocal Rank Fusion.
- Incremental indexing of added, modified, and deleted files.
- Saved indexes and query-result caching.
- Individual and dataset-based search and answer generation.
- Recall@k evaluation.
- Local HTTP API with interactive documentation.
- Pydantic models for structured inputs and outputs.

## Instructions

### Requirements

- Python compatible with the version specified in `pyproject.toml`.
- The `uv` package and environment manager.
- The vLLM corpus and question datasets supplied with the project.
- Internet access for the initial installation and model downloads.

The system supports CPU execution. In the current implementation, answer generation uses CUDA when available and otherwise falls back to the CPU. Semantic embeddings are generated on the CPU.

### Installation

From the repository root:

```bash
uv sync
```

Or:

```bash
make install
```

### Included data

The repository includes:

- `data/raw/vllm-0.10.1/`: vLLM source code and documentation.
- `data/datasets/UnansweredQuestions/`: questions used for retrieval testing.
- `data/datasets/AnsweredQuestions/`: reference answers and sources
  used for evaluation.

The indexer recursively scans `data/raw/` for `.py`, `.md`, and `.txt`
files.

Run commands from the repository root because data paths are relative to the current working directory.

### Build the index

Build the default lexical index:

```bash
uv run python -m src index --max_chunk_size 2000
```

Build the lexical index and semantic embeddings:

```bash
uv run python -m src index --max_chunk_size 2000 --method semantic
```

Or:

```bash
uv run python -m src index --max_chunk_size 2000 --method hybrid
```

A lexical index is maintained for every method. The semantic and hybrid options additionally produce `embeddings.npy`.

Generated files are saved under `data/processed/`.

### Search for sources

```bash
uv run python -m src search \
    "What is the default timeout value for vLLM RPC operations?" \
    --k 5
```

Select semantic retrieval:

```bash
uv run python -m src search \
    "How does vLLM manage GPU memory?" \
    --k 5 \
    --method semantic
```

Select hybrid retrieval:

```bash
uv run python -m src search \
    "How does vLLM manage GPU memory?" \
    --k 5 \
    --method hybrid
```

Search prints source file paths and character offsets. It does not generate an answer.

`k` is the maximum number of sources requested. Lexical retrieval can return fewer results when fewer chunks match the query.

### Generate an answer

```bash
uv run python -m src answer \
    "What interface should a multimodal model class inherit from in vLLM?" \
    --k 5
```

The first generation command downloads the model if it is not already available in the Hugging Face cache.

### Search a dataset

```bash
uv run python -m src search_dataset \
    data/datasets/UnansweredQuestions/dataset_docs_public.json \
    5 \
    data/output/search_results/UnansweredQuestions
```

**For code questions, replace `dataset_docs_public.json` with `dataset_code_public.json`.**

Each output file uses the input dataset's filename.

Runs using the same output directory and filename overwrite the previous results. Use separate directories when comparing retrieval methods.

### Generate dataset answers

```bash
uv run python -m src answer_dataset \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    data/output/search_results_and_answer/UnansweredQuestions
```

**Replace `dataset_docs_public.json` with `dataset_code_public.json` for code questions.**

This command uses the sources already recorded in the search-results file. It does not run retrieval again.

### Evaluate retrieval

```bash
uv run python -m src evaluate \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    data/datasets/AnsweredQuestions/dataset_docs_public.json
```

**Replace `dataset_docs_public.json` with `dataset_code_public.json` for code questions.**

### Use the Makefile

Commands can also be passed through `make run`:

```bash
make run ARGS='index --max_chunk_size 2000'
make run ARGS='search "What is vLLM?" --k 5'
make run ARGS='answer "What is vLLM?" --k 5 --method hybrid'
make run ARGS='api'
```

`make run` without arguments displays the available CLI commands.

## System architecture

### Main modules

| Module | Responsibility |
| --- | --- |
| `chunker.py` | Split files, track source offsets, and tokenize text. |
| `indexer.py` | Build indexes and detect corpus changes. |
| `lexical_search.py` | Manage Tantivy documents and lexical queries. |
| `retriever.py` | Run retrieval, combine rankings, manage query caching, and build context. |
| `search.py` | Expose individual and dataset search operations. |
| `generate.py` | Load Qwen and generate individual or dataset answers. |
| `evaluate.py` | Compare retrieved sources with reference sources. |
| `models.py` | Define Pydantic data models. |
| `api.py` | Expose operations through HTTP endpoints. |
| `__main__.py` | Register CLI commands and handle command-line errors. |

### Indexing pipeline

1. Scan the corpus and collect file modification timestamps.
2. Compare the current corpus with saved metadata.
3. Split new or modified files into chunks.
4. Record each chunk's text and source location.
5. Update the Tantivy lexical index.
6. Generate or update semantic embeddings when requested.
7. Save chunks and index metadata.

### Query pipeline

1. Validate the question and retrieval parameters.
2. Check whether matching query results are cached.
3. Run lexical, semantic, or hybrid retrieval when necessary.
4. Convert selected chunks into `MinimalSource` objects.
5. Read the corresponding passages from the original files.
6. Return the sources or pass their text to the generation model.

### Saved data

| Path | Contents |
| --- | --- |
| `data/processed/chunks.json` | Chunk text, source locations, and chunk IDs. |
| `data/processed/tantivy/` | Persistent lexical index. |
| `data/processed/embeddings.npy` | Normalized semantic embeddings, when built. |
| `data/processed/index_metadata.json` | Chunk-size configuration and file modification timestamps. |
| `data/processed/query_cache.json` | Previously retrieved sources for queries. |

The original corpus must remain available because context construction reads passages from their source files.

## Chunking strategy

The project uses different splitting strategies according to file type.

### Python

Python files use `RecursiveCharacterTextSplitter.from_language()` with `Language.PYTHON`.

This uses language-specific separators to favor meaningful boundaries, while still splitting larger sections when necessary.

### Markdown

Markdown files use `ExperimentalMarkdownSyntaxTextSplitter` with heading levels `#`, `##`, and `###`.

Headers are retained. Sections larger than the configured chunk size are split again with a recursive character splitter.

### Plain text

Text files use `RecursiveCharacterTextSplitter`.

### Chunk size and overlap

The default chunk size is 2000 characters, with a supported range of 1 to 2000.

Recursive splitting uses an overlap of:

```python
overlap = chunk_size // 10
```

For a chunk size of 2000, this gives a 200-character overlap.

Smaller chunks can isolate relevant information, but may lose context and greatly increase the number of chunks. Larger chunks preserve more context, but can include unrelated text and increase generation costs.

### Source locations

Each chunk records:

- The original file path.
- Its starting character index, inclusive.
- Its ending character index, exclusive.

These offsets allow the program to recover the passage using:

```python
text[start:end]
```

For Markdown sections, the program locates the section in the original text before calculating offsets for any smaller chunks.

## Retrieval methods

### Lexical retrieval: BM25 with Tantivy

The default method uses Tantivy to index and rank chunks.

BM25 considers term frequency, how common a term is across documents, and document length. It favors useful matches without allowing repeated terms to increase scores without limit.

The custom tokenizer:

- Converts text to lowercase.
- Keeps letters, digits, and underscores.
- Replaces other characters with spaces.
- Preserves complete underscore-separated identifiers.
- Also adds the individual components of those identifiers.

For example:

```text
load_lora_adapter
```

Produces:

```text
load_lora_adapter load lora adapter
```

The same preprocessing is applied to indexed text and search questions.

Tantivy uses its built-in `whitespace` tokenizer to split the text already preprocessed by `ChunkText.tokenize()`.

### File-path ranking

Chunk content and file paths are indexed in separate searchable fields:

- `content`: the chunk text.
- `path_text`: tokens from the file path.

Path matches contribute to the final score with a multiplier of `0.8`. This allows filenames and directory names to help retrieval without mixing path tokens directly into the content field.

The stored `file_path` field uses exact values so all chunks belonging to a changed or deleted file can be removed together.

### Semantic retrieval

Semantic retrieval uses:

```text
sentence-transformers/all-MiniLM-L6-v2
```

Chunk embeddings are generated on the CPU and normalized before being
saved.

The question is encoded with the same model. Similarity is calculated
with:

```python
scores = embeddings @ question_embedding
```

Because both embeddings are normalized, this dot product corresponds to cosine similarity.

The chunks with the highest similarity scores are selected.

### Hybrid retrieval

Hybrid retrieval combines lexical and semantic rankings using Reciprocal Rank Fusion, or RRF.

Each ranked occurrence contributes:

```text
contribution = 1 / (60 + rank)
```

Ranks start at 1. If the same chunk appears in both rankings, its two contributions are added.

For example, a chunk ranked second by BM25 and fourth by semantic search receives:

```text
1 / (60 + 2) + 1 / (60 + 4)
```

Chunks are sorted by their combined scores, and the top `k` are returned.

The current implementation retrieves up to `max(k, 7)` candidates from each method, capped by the available number of chunks.

RRF combines ranking positions rather than directly adding BM25 scores to embedding similarities.

## Answer generation

The default language model is `Qwen/Qwen3-0.6B`.

Retrieved passages are labeled and included in a prompt that asks the model to:

- Answer using only the provided sources.
- Give a direct and concise response.
- Include exact names, values, or commands when relevant.
- Avoid repeating the question.
- State that it does not know when the sources are insufficient.

The tokenizer's chat template prepares the prompt, with thinking mode disabled. Generation runs under `torch.inference_mode()` and allows up to 250 new tokens.

Before generation, the input length is checked against:

```text
model context limit - maximum new tokens
```

This reserves space for the answer. Exceeding the input budget raises an error asking the caller to reduce `k`.

Being within the model's context limit does not guarantee that enough RAM or GPU memory is available. Retrieving very large amounts of context can still be expensive.

## Incremental indexing

Incremental indexing is part of the normal `index` command.

For each supported file, the metadata stores its relative path and modification time in nanoseconds.

On subsequent runs, the indexer identifies:

- Added files.
- Modified files.
- Deleted files.

Unchanged chunks retain their IDs. Chunks belonging to changed or deleted files are removed from the lexical index. New and modified files are split and indexed again.

When semantic embeddings are available and compatible with the saved chunks, unchanged embedding rows are reused. Only new chunk texts are encoded.

A full rebuild is used when the saved state cannot be reused, including when the chunk size changes.

Tantivy may merge index segments internally. This is separate from reading and re-chunking unchanged source files.

To test incremental indexing:

1. Index a small corpus.
2. Run indexing again without changes.
3. Modify one file and run indexing again.
4. Add a file and repeat.
5. Delete a file and repeat.

## Caching

### Index reuse

If the corpus and `max_chunk_size` have not changed, existing indexes are reused. Semantic embeddings are generated when required by the selected retrieval method and are not already available.

### Query-result caching

Retrieved sources are cached using:

- The question.
- The requested `k`.
- The retrieval method.

A cache hit avoids repeating retrieval, but source text is still read to reconstruct the context. 

The cache is cleared when the index is updated. Query caching stores retrieval results, not generated answers.

## Local HTTP API

Start the API with:

```bash
uv run python -m src api
```

Or:

```bash
make run ARGS='api'
```

Interactive documentation is available at:

```text
http://127.0.0.1:8000/docs
```

The launcher opens this URL in the browser. If the browser opens before the server is ready, refresh the page.

### Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/search` | Retrieve sources for one question. |
| GET | `/answer` | Generate an answer for one question. |
| POST | `/search_dataset` | Search a dataset and save results. |
| POST | `/answer_dataset` | Generate answers from saved search results. |


The API validates positive `k` values and restricts the retrieval method to `bm25`, `semantic`, or `hybrid`.

Dataset paths refer to files on the machine running the server.

## Performance analysis

### Recall@5 evaluation

Recall@5 measures the fraction of reference sources found among the first five retrieved sources.

A retrieved source is considered a match when:

1. Both sources have the same file path.
2. Their character-span intersection-over-union (IoU) is at least `0.05`.

```text
IoU = intersection length / union length
```

Recall is calculated per question and averaged across all evaluated questions. Questions without reference sources are excluded, while missing questions contribute zero recall.

### Retrieval accuracy

The public evaluation datasets contain 100 documentation questions and 99 code questions.

During development, different path-field weights were tested using Tantivy lexical retrieval:

| Configuration | Code Recall@5 | Docs Recall@5 |
| --- | ---: | ---: |
| Separate path field, multiplier 0.2 | 63.6% | 81.0% |
| Separate path field, multiplier 0.8 | 70.7% | 84.0% |

The final retrieval methods are evaluated separately to compare their accuracy:

| Method | Code Recall@5 | Docs Recall@5 |
| --- | ---: | ---: |
| BM25 | 70.7% | 84.0% |
| Semantic | 35.4% | 63.0% |
| Hybrid | 67.7% | 83.0% |

The required thresholds are 50% for code and 80% for documentation.

### Indexing performance

The following indexing times were measured using the default `max_chunk_size` of 2000 characters:

| Method | Indexing time (s) | Within 300s limit |
| --- | ---: | ---: |
| BM25 | 3 | yes |
| Semantic | 291 | yes |
| Hybrid | 295 | yes |

All measurements were performed using a complete index rebuild, without incremental indexing or caching. Indexing time varies depending on the retrieval method, with semantic and hybrid indexing taking significantly longer due to the additional computation required to generate embeddings. Performance may also vary depending on the machine and corpus size.

### Retrieval throughput

Retrieval performance is measured using `search_dataset` with `k=5` for each retrieval method.

| Method | Docs (100 questions) | Code (99 questions) | Total (199 questions) |
| --- | ---: | ---: | ---: |
| BM25 | 1s | 1s | 2s |
| Semantic | 5s | 5s | 10s |
| Hybrid | 6s | 6s | 12s |


Retrieval tests reused existing indexes without rebuilding them, with the query-result cache cleared before each benchmark.

## Design decisions

* **Separate retrieval from generation**: `retrieve()` returns sources and context independently of the language
model. This allows the CLI, API, and evaluation code to share retrieval logic
without loading Qwen when only search results are needed.

* **Reuse resources during dataset processing**: Indexes, embeddings, and models are loaded once per dataset operation
and reused across questions. This avoids repeated loading costs inside the loop.

* **Preserve original source offsets**: Generated context comes from the original source files using stored
character offsets. This keeps retrieved passages traceable to their locations in the corpus.

* **Use stable chunk IDs**: Tantivy documents store UUID-based chunk IDs. These IDs connect search
results to the chunk metadata independently of Tantivy's internal document addresses.

* **Use separate content and path fields**: File paths can provide useful clues, especially for code questions.
Keeping them separate makes their influence adjustable through a query-time multiplier.

* **Validate structured data with Pydantic**: Pydantic models define the expected structure of datasets, sources,
search results, and generated answers.

* **Handle errors at the application boundaries**: Shared operations raise errors when they cannot complete. The CLI reports failures through messages and exit codes. The API translates supported errors into HTTP responses.

## Challenges faced

### Moving from rank_bm25 to bm25s and then Tantivy

The first lexical implementation used `rank_bm25`. It helped establish the initial retrieval pipeline and understand BM25 scoring.

The project later moved to `bm25s` while improving retrieval performance and saving the index to disk.

Incremental indexing then introduced another requirement: updating documents without rebuilding the entire lexical index through the existing pipeline. The implementation was migrated to Tantivy because the existing bm25s approach did not support the incremental document additions and deletions required by the project.

These migrations took considerable extra development time. Loading, saving, querying, chunk identification, tokenization, and evaluation had to be adapted and tested again.

### Different results after changing retrieval libraries

Using BM25 in different libraries did not produce identical rankings. Tokenization, scoring details, and query construction affected the results. The Tantivy version was adjusted to use the custom tokenization in `ChunkText` for both document content and questions.

### Balancing file-path relevance

Including file paths improved code retrieval, but initially reduced documentation recall.

Separating file paths from content and applying a boost of 0.8, selected after testing different weights, allowed their influence on retrieval scores to be adjusted independently without affecting the content field's token statistics.

### Preserving Markdown source locations

Markdown sections are matched to their original files so that source offsets remain accurate. When a section is split again, its original starting offset is added to the offsets of its smaller chunks.

### Keeping embeddings aligned with chunks

Incremental updates change the chunk list. Unchanged chunks and their corresponding embedding rows must be kept in the same order, followed by new chunks and their new embeddings.

A matching row count alone is not a complete integrity check, so the index files should be managed together.

### Large contexts and limited memory

Tests with hundreds of retrieved sources caused slow generation and memory failures.

The generation code now checks the prompt length before running the model. Reasonable retrieval sizes remain important because the model's context limit is not a guarantee of available memory.

### Retrieval and answer quality

Retrieving a relevant source does not guarantee a correct generated answer. The language model may overlook important information, focus on irrelevant passages, or generate an incomplete response.

Additionally, answer quality is limited by the capabilities of the lightweight `Qwen/Qwen3-0.6B` model, which may struggle with complex questions or detailed reasoning, even when the correct context is provided.

Increasing k may improve recall by retrieving more relevant sources, but it can also introduce unnecessary context and increase processing time.

Combining lexical and semantic retrieval does not necessarily guarantee better performance, as hybrid retrieval may not always outperform either method individually.

## Limitations and possible improvements

- File-change detection uses timestamps rather than content hashes.
- The query cache is a JSON file intended for simple local use.
- Separate CLI invocations of answer reload the generation model, increasing startup time. Keeping the model loaded in a persistent process could improve performance.
- Answer quality is limited by the lightweight `Qwen/Qwen3-0.6B` model, which may produce inaccurate or incomplete responses even when relevant sources are retrieved. Supporting alternative language models could improve accuracy and flexibility.
- Very small chunks increase the number of indexed entries, potentially increasing storage requirements and processing time.
- An optional reranking step could improve passage selection by evaluating and reordering retrieved chunks before passing them to the generation model.

## Resources

### Libraries

#### Libraries used

- [Python Fire](https://github.com/google/python-fire)
- [Tantivy Python](https://github.com/quickwit-oss/tantivy-py)
- [Sentence Transformers](https://huggingface.co/sentence-transformers)
- LangChain
- FastAPI

#### Libraries explored during development

- [BM25s](https://github.com/xhluca/bm25s)
- [rank_bm25](https://github.com/dorianbrown/rank_bm25)

### Educational resources

- [What is Retrieval-Augmented Generation (RAG)?](https://www.youtube.com/watch?v=T-D1OfcDW1M)
- [Chat Templates for Text LLMs](https://huggingface.co/docs/transformers/main/chat_template_basics)
- [Transformers, the tech behind LLMs](https://www.youtube.com/watch?v=wjZofJX0v4M)
- [Attention in transformers, step-by-step](https://www.youtube.com/watch?v=eMlx5fFNoYc)
- [How do vector indexes work?](https://www.youtube.com/watch?v=JhlWsktWBe4)
- [Top 3 RAG Retrieval Strategies: Sparse, Dense, & Hybrid Explained](https://www.youtube.com/watch?v=r0Dciuq0knU)
- [HTTP Request Methods | GET, POST, PUT, DELETE](https://www.youtube.com/watch?v=tkfVQK6UxDI)
- [FastAPI explained in 2 minutes](https://www.youtube.com/watch?v=umbU5Pk03CM)
- [Tantivy-py documentation](https://github.com/quickwit-oss/tantivy-py/blob/master/docs/tutorials.md)

### Tools 

- [Kaggle](https://www.kaggle.com/): GPU-based generation testing with CUDA.
- [Notion](https://www.notion.com/): Notes on concepts such as BM25, transformers, and Reciprocal Rank Fusion.

The project subject and provided evaluation materials were also referenced for data formats, CLI requirements, and retrieval evaluation criteria.

### Use of AI

AI assistance was used during development for:

- Understanding RAG concepts, BM25, embeddings, and Reciprocal Rank Fusion.
- Discussing the migration from BM25s to Tantivy.
- Debugging tokenization, source offsets, and incremental indexing.
- Interpreting errors and assisting with type annotations and type checking.
- Reviewing error handling, docstrings, and documentation.
- Exploring ways to improve retrieval accuracy and answer generation.

AI suggestions were reviewed and tested against the implementation. Some required corrections or further investigation, particularly when selecting retrieval libraries and maintaining consistent behavior during migrations.