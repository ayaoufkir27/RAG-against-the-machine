from .chunker import ChunkText


try:
    chunker = ChunkText()
    chunked_texts = chunker.split_texts()
    # for chunk in chunked_texts:
    #     print(chunk)
    #     print(f'LENGTH: {len(chunk)}')
    #     print('=============================')
    # print(len(chunker.chunked_texts))
except ValueError as e:
    print(f"Error: {e}")
