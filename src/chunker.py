from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_text_splitters import ExperimentalMarkdownSyntaxTextSplitter
from langchain_core.documents import Document
from .models import MinimalSource
from tqdm import tqdm  # type: ignore[import-untyped]


class ChunkText:
    """Split source files into chunks and track their original locations.

    Attributes:
        directory: Root directory containing the source files.
        chunk_size: Maximum chunk size in characters.
        overlap: Character overlap used by recursive splitters.
        sources: Source locations corresponding to the generated chunks.
        chunked_texts: Text of the generated chunks.
        headers_to_split_on: Markdown heading levels used for splitting.
    """
    def __init__(self, directory: Path, chunk_size: int) -> None:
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

    def _file_splitter(self, suffix: str
                       ) -> (RecursiveCharacterTextSplitter
                             | ExperimentalMarkdownSyntaxTextSplitter
                             | None):
        """Choose a splitter based on the file extension.

        Args:
            suffix: File extension, including the leading dot.

        Returns:
            A splitter for Python, Markdown, or plain text files.
            Returns None for unsupported extensions.
        """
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

    def _resplit_docs(self, docs: list[Document]) -> list[Document]:
        """Split oversized documents while preserving source offsets.

        Args:
            docs: Documents with a start_index in their metadata.

        Returns:
            Documents within the chunk-size limit, with start indexes
            relative to the original file.
        """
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

    def _docs_sources(self, file: Path, text: str) -> list[Document]:
        """Split a file's text and determine chunk start indexes.

        Args:
            file: Source file path, used to select the splitter.
            text: Complete text read from the source file.

        Returns:
            Chunk documents with start indexes in their metadata.
            Returns an empty list for unsupported file extensions.

        Raises:
            ValueError: If a Markdown chunk cannot be located in the
                original text.
        """
        splitter = self._file_splitter(file.suffix)
        if splitter is None:
            return []

        if isinstance(splitter, RecursiveCharacterTextSplitter):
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

    def split_texts(self, files: list[Path] | None = None) -> list[str]:
        """Read and split files, updating chunk texts and source locations.

        Args:
            files: Files to process. If None, recursively discover Python,
                Markdown, and text files in the corpus directory.
                An empty list processes no files.

        Returns:
            Generated chunk texts. Matching source locations are stored
            in self.sources in the same order.

        Raises:
            ValueError: If automatic discovery finds an invalid directory
                or no supported files, or a chunk cannot be located.
            OSError: If a source file cannot be read.
            UnicodeDecodeError: If a source file is not valid UTF-8.
        """
        self.sources.clear()
        self.chunked_texts.clear()

        if files is None:
            if not self.directory.is_dir():
                raise ValueError("corpus dirctory not found: "
                                 f"{self.directory}")
            files = [file for file in self.directory.rglob("*")
                     if file.is_file()
                     and file.suffix in {".py", ".md", ".txt"}]
            if not files:
                raise ValueError("no .py, .md or .txt files found to chunk")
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
    def tokenize(text: str) -> list[str]:
        """Tokenize text while retaining underscore-separated identifiers.

        Args:
            text: Text to tokenize.

        Returns:
            Lowercase tokens containing letters, digits, or underscores.
            Identifiers containing underscores also contribute their
            nonempty components. Duplicate tokens are preserved.
        """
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
