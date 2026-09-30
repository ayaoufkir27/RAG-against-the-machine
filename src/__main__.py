from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter


# directory = Path("data/raw/vllm-0.10.1")

# for file in directory.rglob("*"):
#     if file.suffix in [".md"]:
#         print(file)

file_path = "data/raw/vllm-0.10.1/.github/PULL_REQUEST_TEMPLATE.md"

with open(file_path) as f:
    text = f.read()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=20, add_start_index=True)
docs = text_splitter.create_documents([text], metadatas=[{"file_path": file_path, "first_character_index": 0, "last_character_index": 0}])

print(docs[0].page_content)
print()
print()
print()
print("METADATA")
print(docs[0].metadata)
