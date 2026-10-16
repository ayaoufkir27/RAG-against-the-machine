import json
import bm25s
from pathlib import Path

import fire
from tqdm import tqdm
from .chunker import ChunkText
from .models import MinimalSource, RagDataset


def sources_match(
    expected: MinimalSource,
    retrieved: MinimalSource
) -> bool:
    if expected.file_path != retrieved.file_path:
        return False

    # Length of the region shared by both sources.
    start = max(
        expected.first_character_index,
        retrieved.first_character_index
    )
    end = min(
        expected.last_character_index,
        retrieved.last_character_index
    )
    intersection = max(0, end - start)

    expected_length = (
        expected.last_character_index
        - expected.first_character_index
    )
    retrieved_length = (
        retrieved.last_character_index
        - retrieved.first_character_index
    )
    union = expected_length + retrieved_length - intersection

    if union <= 0:
        return False

    return intersection / union > 0.05


def test_recall(
    dataset_path: str,
    index_dir: str = "data/processed"
) -> None:
    save_dir = Path(index_dir)

    with (save_dir / "chunks.json").open(
        "r", encoding="utf-8"
    ) as file:
        chunks = json.load(file)

    bm25 = bm25s.BM25.load(str(save_dir / "bm25"))

    dataset = RagDataset.model_validate_json(
        Path(dataset_path).read_text(encoding="utf-8")
    )

    if len(chunks) != bm25.scores["num_docs"]:
        raise ValueError("The chunks and BM25 index do not match")

    if not chunks:
        raise ValueError("No chunks available to search")

    total_recall = 0.0
    tested = 0
    skipped = 0

    for item in tqdm(dataset.rag_questions, desc="Testing recall@5"):
        expected_sources = getattr(item, "sources", [])

        if not expected_sources:
            skipped += 1
            continue

        tokens = ChunkText.tokenize(item.question)
        ids, scores = bm25.retrieve(
            [tokens],
            k=min(5, len(chunks)),
            show_progress=False
        )
        top_indexes = ids[0]

        retrieved_sources = []
        for index in top_indexes:
            retrieved_sources.append(
                MinimalSource(**chunks[index]["source"])
            )

        found = 0
        for expected in expected_sources:
            for retrieved in retrieved_sources:
                if sources_match(expected, retrieved):
                    found += 1
                    break

        recall = found / len(expected_sources)
        total_recall += recall
        tested += 1

        tqdm.write(
            f"{item.question_id}: {found}/{len(expected_sources)} "
            f"— recall@5: {recall:.1%}"
        )

    if tested == 0:
        print("No questions with expected sources to evaluate.")
        return

    print(f"\nAverage recall@5: {total_recall / tested:.1%}")
    print(f"Questions tested: {tested}")
    print(f"Questions skipped without expected sources: {skipped}")


if __name__ == "__main__":
    try:
        fire.Fire(test_recall)
    except (ValueError, OSError, EOFError) as e:
        print(f"Error: {e}")