from .chunker import ChunkText
from rank_bm25 import BM25Okapi


try:
    chunker = ChunkText()
    chunked_texts = chunker.split_texts()
    tokenized_chunk = []
    for chunk in chunked_texts:
        tokenized_chunk.append(chunk.lower().split())
    bm25 = BM25Okapi(tokenized_chunk)
    question = "How can you manually set the attention backend in vLLM?"
    tokenized_question = question.lower().split()
    scores = bm25.get_scores(tokenized_question)
    best = scores.argmax()
    print(f"Chunk {best}: {scores[best]}")
    print(chunker.sources[best])
    print(chunked_texts[best])
    # for i, score in enumerate(scores):
    #     print(f"Chunk {i}: {score}")

    
except ValueError as e:
    print(f"Error: {e}")
