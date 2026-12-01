from typing import Any, cast
from transformers import AutoModelForCausalLM, Qwen3ForCausalLM
from transformers.models.auto.tokenization_auto import AutoTokenizer
from transformers.tokenization_utils_base import (BatchEncoding,
                                                  PreTrainedTokenizerBase)
import torch
from pathlib import Path
from tqdm import tqdm  # type: ignore[import-untyped]
from .retriever import retrieve
from .models import StudentSearchResults, StudentSearchResultsAndAnswer
from .models import MinimalAnswer
from .retriever import context_from_sources


def prompt(context: str, question: str) -> str:
    return f"""Answer the question using only the sources below.
Give a direct, concise answer.
Include the exact name, value, or command when the question asks for one.
Do not repeat the question.
If the sources do not provide enough information, respond only:
"I don't know based on the provided sources."

Sources:
{context}

Question: {question}
Answer:
"""


def generate_answer(question: str,
                    context: str,
                    tokenizer: PreTrainedTokenizerBase,
                    model: Any) -> str:
    prompt_text = prompt(context, question)
    device = model.device

    messages = [{"role": "user", "content": prompt_text}]
    inputs = cast(BatchEncoding, tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        enable_thinking=False,
        return_dict=True
    )).to(device)
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=250)

    input_len = inputs["input_ids"].shape[1]
    generated = outputs[0][input_len:]
    return tokenizer.decode(generated, skip_special_tokens=True)


def load_model() -> tuple[PreTrainedTokenizerBase, Qwen3ForCausalLM]:
    torch.set_num_threads(4)
    model_name = "Qwen/Qwen3-1.7B"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    return tokenizer, model


def answer(question: str, k: int, method: str = "bm25") -> str | None:
    try:
        context, _ = retrieve(question, k, method=method)
        tokenizer, model = load_model()

        return generate_answer(question, context, tokenizer, model)
    except FileNotFoundError:
        print("Error: index files not found. build the index first")
    except ValueError as e:
        print(f"Error: {e}")

    return None


def answer_dataset(student_search_results_path: str,
                   save_directory: str) -> Path:
    results = StudentSearchResults.model_validate_json(
        Path(student_search_results_path).read_text())

    tokenizer, model = load_model()
    answers = []
    for result in tqdm(results.search_results, desc="Generating answers"):
        context = context_from_sources(result.retrieved_sources)
        question = result.question
        answer = generate_answer(question, context, tokenizer, model)
        item = MinimalAnswer(
            question_id=result.question_id,
            question=question,
            retrieved_sources=result.retrieved_sources,
            answer=answer
        )
        answers.append(item)

    results_and_answers = StudentSearchResultsAndAnswer(
        search_results=answers, k=results.k)
    save_dir = Path(save_directory)
    save_dir.mkdir(parents=True, exist_ok=True)
    output_path = save_dir / Path(student_search_results_path).name
    output_path.write_text(results_and_answers.model_dump_json(indent=2),
                           encoding="utf-8")

    return output_path


def cli_answer_dataset(student_search_results_path: str,
                       save_directory: str) -> None:
    output_path = answer_dataset(student_search_results_path, save_directory)
    print(f"Saved student_search_results_and_answer to {output_path}")
