from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_text_splitters import ExperimentalMarkdownSyntaxTextSplitter
from .models import MinimalSource
from tqdm import tqdm
import bm25s


class ChunkText:
    def __init__(self, directory, chunk_size) -> None:
        if chunk_size > 2000 or chunk_size < 1:
            raise ValueError("Chunk size must be between 1 and 2000")
        self.directory: Path = directory
        self.chunk_size: int = chunk_size
        self.overlap: int = self.chunk_size // 10
        self.sources: list[MinimalSource] = []
        self.chunked_texts: list[str] = []
        self.headers_to_split_on: list[tuple[str, str]] = [
            ('#', 'h1'),
            ('##', 'h2'),
            ('###', 'h3')
        ]

    def _file_splitter(self, suffix):
        if suffix == ".md":
            return ExperimentalMarkdownSyntaxTextSplitter(
                headers_to_split_on=self.headers_to_split_on,
                strip_headers=False
            )
        if suffix == ".py":
            return RecursiveCharacterTextSplitter.from_language(
                language=Language.PYTHON,
                chunk_size=self.chunk_size,
                add_start_index=True,
                chunk_overlap=self.overlap
            )
        if suffix == ".txt":
            return RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                add_start_index=True,
                chunk_overlap=self.overlap
            )

        return None

    def _resplit_docs(self, docs):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            add_start_index=True,
            chunk_overlap=self.overlap
        )

        results = []
        for doc in docs:
            if len(doc.page_content) <= self.chunk_size:
                results.append(doc)
                continue
            chunks = splitter.create_documents([doc.page_content])
            start = doc.metadata["start_index"]
            for chunk in chunks:
                chunk.metadata["start_index"] += start
                results.append(chunk)

        return results

    def _docs_sources(self, file, text):
        splitter = self._file_splitter(file.suffix)
        if splitter is None:
            return []

        if file.suffix != ".md":
            return splitter.create_documents([text])

        docs = splitter.split_text(text)
        i = 0
        for doc in docs:
            idx = text.find(doc.page_content, i)
            if idx == -1:
                raise ValueError("Chunk not found in original text")
            doc.metadata["start_index"] = idx
            i = idx + len(doc.page_content)

        docs = self._resplit_docs(docs)

        return docs

    def split_texts(self, files=None):
        self.sources.clear()
        self.chunked_texts.clear()

        if files is None:
            files = [file for file in self.directory.rglob("*")
                     if file.is_file()
                     and file.suffix in {".py", ".md", ".txt"}]
        # for file in self.directory.rglob("*"):
        #     if file.is_file() and file.suffix in [".py", ".md", ".txt"]:
        #         files.append(file)
        for file in tqdm(files, desc="Chunking"):
            text = file.read_text(encoding="utf-8")
            docs = self._docs_sources(file, text)
            for doc in docs:
                start = doc.metadata["start_index"]
                end = start + len(doc.page_content)
                self.sources.append(MinimalSource(
                    file_path=str(file),
                    first_character_index=start,
                    last_character_index=end
                ))
                self.chunked_texts.append(doc.page_content)

        return self.chunked_texts

    @staticmethod
    def tokenize(text):
        cleaned = ""

        for char in text.lower():
            if char.isalnum() or char == "_":
                cleaned += char
            else:
                cleaned += " "

        tokens = []
        for word in cleaned.split():
            tokens.append(word)

            if "_" in word:
                for part in word.split("_"):
                    if part and part != word:
                        tokens.append(part)

        return tokens

    def build_bm25(self, chunked_texts):
        if not chunked_texts:
            raise ValueError("No chunks available to index")

        tokenized_chunk = []
        for chunk in chunked_texts:
            tokenized_chunk.append(self.tokenize(chunk))

        bm25 = bm25s.BM25()
        bm25.index(tokenized_chunk)
        return bm25
