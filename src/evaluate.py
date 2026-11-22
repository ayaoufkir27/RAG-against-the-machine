from pathlib import Path
from .models import RagDataset, StudentSearchResults, AnsweredQuestion
from tqdm import tqdm
# from pydantic import ValidationError


def sources_match(expected, retrieved):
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


def recall_at_k(expected_sources, retrieved_sources, k):
    if not expected_sources or k <= 0:
        return 0.0

    found = 0
    for expected in expected_sources:
        for retrieved in retrieved_sources[:k]:
            if sources_match(expected, retrieved):
                found += 1
                break

    return found / len(expected_sources)


def evaluate(student_search_results_path, dataset_path):
    try:
        if not isinstance(student_search_results_path, str):
            raise ValueError(f"student_search_results_path should be a string")
        if not isinstance(dataset_path, str):
            raise ValueError(f"dataset_path should be a string")
        dataset = RagDataset.model_validate_json(Path(dataset_path).read_text())
        results = StudentSearchResults.model_validate_json(
            Path(student_search_results_path).read_text())

        total_recall = 0.0
        tested = 0
        for item in tqdm(dataset.rag_questions,
                        desc=f"Testing recall@{results.k}"):
            if not isinstance(item, AnsweredQuestion) or not item.sources:
                continue

            retrieved_sources = []
            for result in results.search_results:
                if result.question_id == item.question_id:
                    retrieved_sources = result.retrieved_sources
                    break

            total_recall += recall_at_k(item.sources, retrieved_sources, results.k)
            tested += 1

        if tested == 0:
            print("no questions with expectes sources to evaluate")
            return
        print(f"\nAverage recall@{results.k}: {total_recall / tested:.1%}")
        print(f"Questions tested: {tested}")
    except FileNotFoundError as e:
        print(f"Error: file not found: {e.filename}")
    # except ValidationError as e:
    #     print(f"Error: {e}")
