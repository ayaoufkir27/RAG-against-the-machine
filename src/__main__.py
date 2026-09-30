from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from .models import MinimalSource


directory = Path("data/raw/vllm-demo")
sources: list[MinimalSource] = []
chunked_texts: list[str] = []

for file in directory.rglob("*"):
    if file.suffix == ".py":
        text_splitter = RecursiveCharacterTextSplitter.from_language(language=Language.PYTHON, chunk_size=2000, chunk_overlap=0, add_start_index=True)
    elif file.suffix == ".md":
        text_splitter = RecursiveCharacterTextSplitter.from_language(language=Language.MARKDOWN, chunk_size=2000, chunk_overlap=0, add_start_index=True)
    elif file.suffix == ".txt":
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=0, add_start_index=True)
    else:
        continue

    text = file.read_text()
    docs = text_splitter.create_documents([text])
    for doc in docs:
        start = doc.metadata["start_index"]
        end = start + len(doc.page_content)
        sources.append(MinimalSource(
            file_path=str(file),
            first_character_index=start,
            last_character_index=end
        ))
        chunked_texts.append(doc.page_content)

        print(f"FILE: {file}")
        print(f"START: {start}")
        print(f"END: {end}")
        print(f"LENGTH: {end - start}")
        print(doc.page_content)
        print("==================================================")
