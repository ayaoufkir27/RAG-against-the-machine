from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    PreTrainedTokenizerBase, BatchEncoding)
import torch
from pathlib import Path
from tqdm import tqdm  # type: ignore[import-untyped]
from .retriever import retrieve
from .models import StudentSearchResults, StudentSearchResultsAndAnswer
from .models import MinimalAnswer
from .retriever import context_from_sources
from typing import Any, cast


def prompt(context: str, question: str) -> str:
    """Build a prompt instructing the model to answer from supplied sources.

    Args:
        context: Retrieved source text used to answer the question.
        question: Question to answer.

    Returns:
        Formatted instructions, sources, and question.
    """
    return f"""Answer the question using only the sources below.
Give a direct, concise answer.
Include the exact name, value, or command when the question asks for one.
Do not repeat the question.
If the sources do not provide enough information, respond only:
"I don't know based on the provided sources."

Sources:
{context}

Question: {question}
"""


def generate_answer(question: str,
                    context: str,
                    tokenizer: PreTrainedTokenizerBase,
                    model: Any) -> str:
    """Generate an answer from a question and retrieved context.

    Args:
        question: Question to answer.
        context: Retrieved source text included in the prompt.
        tokenizer: Tokenizer associated with the generation model.
        model: Loaded causal language model used for generation.

    Returns:
        Generated answer text without the input prompt or special tokens.

    Raises:
        ValueError: If the prompt exceeds the model's input budget.
        RuntimeError: If model execution fails, including insufficient
            device memory.
    """
    prompt_text = prompt(context, question)
    messages = [{"role": "user", "content": prompt_text}]

    inputs = cast(BatchEncoding, tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_tensors="pt", enable_thinking=False, return_dict=True))

    input_ids = cast(torch.Tensor, inputs["input_ids"])
    input_len = input_ids.shape[1]
    max_new_tokens = 250
    context_limit = model.config.max_position_embeddings
    max_input_tokens = context_limit - max_new_tokens

    if input_len > max_input_tokens:
        raise ValueError(f"Prompt has {input_len} tokens; "
                         f"input limit is {max_input_tokens}. reduce k.")
    inputs = inputs.to(model.device)
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)
    generated = outputs[0][input_len:]
    return tokenizer.decode(generated, skip_special_tokens=True)


def load_model() -> tuple[PreTrainedTokenizerBase, Any]:
    """Load the default tokenizer and answer-generation model.

    Uses Qwen/Qwen3-0.6B on CUDA when available, otherwise on CPU.

    Returns:
        A tuple containing the tokenizer and loaded model.

    Raises:
        OSError: If required model or tokenizer files cannot be loaded.
        RuntimeError: If model initialization or device allocation fails.
    """
    model_name = "Qwen/Qwen3-0.6B"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    return tokenizer, model


def answer(question: str, k: int, method: str = "bm25") -> str:
    """Retrieve sources and generate an answer to a question.

    Args:
        question: Question to answer.
        k: Maximum number of sources to retrieve.
        method: Retrieval method: bm25, semantic, or hybrid.

    Returns:
        Answer generated from the retrieved context.

    Raises:
        ValueError: If an input is invalid or the prompt is too long.
        OSError: If required files cannot be accessed.
        RuntimeError: If model loading or generation fails.
    """
    context, _ = retrieve(question, k, method=method)
    tokenizer, model = load_model()

    return generate_answer(question, context, tokenizer, model)


def answer_dataset(student_search_results_path: str,
                   save_directory: str) -> Path:
    """Generate answers from saved search results and write a JSON file.

    Args:
        student_search_results_path: Path to the search results JSON file.
        save_directory: Directory where the answers will be saved.

    Returns:
        Path to the saved results and answers JSON file.

    Raises:
        ValueError: If input data fails validation or a prompt is too long.
        OSError: If required files cannot be read or output cannot be saved.
        UnicodeDecodeError: If a text input file is not valid UTF-8.
        RuntimeError: If model loading or generation fails.
    """
    if not isinstance(student_search_results_path, str):
        raise ValueError("student_search_results_path must be a string")
    if not isinstance(save_directory, str):
        raise ValueError("save_directory must be a string")
    results = StudentSearchResults.model_validate_json(
        Path(student_search_results_path).read_text())

    tokenizer, model = load_model()
    answers = []
    for result in tqdm(results.search_results, desc="Generating answers"):
        context = context_from_sources(result.retrieved_sources)
        question = result.question
        answer = generate_answer(question, context, tokenizer, model)
        result = MinimalAnswer(
            question_id=result.question_id,
            question=question,
            retrieved_sources=result.retrieved_sources,
            answer=answer
        )
        answers.append(result)

    results_and_answers = StudentSearchResultsAndAnswer(
        search_results=answers,
        k=results.k
    )
    save_dir = Path(save_directory)
    save_dir.mkdir(parents=True, exist_ok=True)
    output_path = save_dir / Path(student_search_results_path).name
    output_path.write_text(
        results_and_answers.model_dump_json(indent=2),
        encoding="utf-8"
    )

    return output_path


def cli_answer_dataset(student_search_results_path: str,
                       save_directory: str) -> None:
    """Generate dataset answers and print the saved file path.

    Args:
        student_search_results_path: Path to the search results JSON file.
        save_directory: Directory where the answers will be saved.

    Returns:
        None.

    Raises:
        ValueError: If input data is invalid or a prompt is too long.
        OSError: If a required file operation fails.
        RuntimeError: If model loading or generation fails.
    """
    output_path = answer_dataset(student_search_results_path, save_directory)
    if not output_path:
        return
    print(f"Saved student_search_results_and_answer to {output_path}")
