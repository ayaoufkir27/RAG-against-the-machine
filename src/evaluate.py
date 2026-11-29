from pathlib import Path
from .models import (
    RagDataset, StudentSearchResults,
    AnsweredQuestion, MinimalSource)
from tqdm import tqdm  # type: ignore[import-untyped]


def sources_match(expected: MinimalSource,
                  retrieved: MinimalSource) -> bool:
    """Check whether two sources refer to sufficiently overlapping text.

    Args:
        expected: Ground-truth source location.
        retrieved: Retrieved source location.

    Returns:
        True if both sources have the same file path and their character
        spans have an intersection-over-union of at least 0.05.
        Returns False otherwise.
    """
    if expected.file_path != retrieved.file_path:
        return False
    start = max(expected.first_character_index,
                retrieved.first_character_index)
    end = min(expected.last_character_index, retrieved.last_character_index)

    inter = max(0, end - start)
    expected_len = (expected.last_character_index
                    - expected.first_character_index)
    retrieved_len = (retrieved.last_character_index
                     - retrieved.first_character_index)
    union = expected_len + retrieved_len - inter

    if union <= 0:
        return False
    iou = inter / union
    return iou >= 0.05


def recall_at_k(expected_sources: list[MinimalSource],
                retrieved_sources: list[MinimalSource],
                k: int) -> float:
    """Calculate the fraction of expected sources found in the top k results.

    Args:
        expected_sources: Ground-truth sources for one question.
        retrieved_sources: Retrieved sources in ranking order.
        k: Maximum number of retrieved sources to examine.

    Returns:
        Recall between 0.0 and 1.0. Returns 0.0 if there are no expected
        sources or k is not positive.
    """
    if not expected_sources or k <= 0:
        return 0.0

    found = 0
    for expected in expected_sources:
        for retrieved in retrieved_sources[:k]:
            if sources_match(expected, retrieved):
                found += 1
                break

    return found / len(expected_sources)


def evaluate(student_search_results_path: str, dataset_path: str) -> None:
    """Evaluate saved search results and print average recall at k.

    Questions are matched by their IDs. Only answered questions with
    expected sources are evaluated. Missing search results contribute
    zero recall.

    Args:
        student_search_results_path: Path to the search results JSON file.
        dataset_path: Path to the dataset JSON file with expected sources.

    Returns:
        None.

    Raises:
        ValueError: If a path argument is not a string, JSON data fails
            validation, or no questions have expected sources.
        OSError: If an input file cannot be read.
        UnicodeDecodeError: If an input file is not valid UTF-8.
    """
    if not isinstance(student_search_results_path, str):
        raise ValueError("student_search_results_path should be a string")
    if not isinstance(dataset_path, str):
        raise ValueError("dataset_path should be a string")
    dataset = RagDataset.model_validate_json(Path(dataset_path).read_text())
    results = StudentSearchResults.model_validate_json(
        Path(student_search_results_path).read_text())

    total_recall = 0.0
    tested = 0
    question_count = 0
    for item in tqdm(dataset.rag_questions,
                     desc=f"Testing recall@{results.k}"):
        if not isinstance(item, AnsweredQuestion) or not item.sources:
            question_count += 1
            continue

        retrieved_sources = []
        for result in results.search_results:
            if result.question_id == item.question_id:
                retrieved_sources = result.retrieved_sources
                break

        total_recall += recall_at_k(item.sources, retrieved_sources, results.k)
        tested += 1

    if tested == 0:
        print("no questions with expected sources to evaluate")
        return
    print(f"\nAverage recall@{results.k}: {total_recall / tested:.1%}")
    print(f"Questions tested: {tested}")
    print(f"Questions skipped: {question_count}")
