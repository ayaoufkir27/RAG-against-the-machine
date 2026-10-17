from .retriever import search_dataset
from pathlib import Path


def sources_match(expected, retrieved):
    pass


def recall_at_k(expected_sources, retrieved_sources, k):
    pass


def evaluate(student_search_results_path, dataset_path):
    student_search_results_path = Path("data/output")