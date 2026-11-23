from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from pathlib import Path
from tqdm import tqdm
from .retriever import retrieve
from .models import StudentSearchResults, StudentSearchResultsAndAnswer
from .models import MinimalAnswer
from .retriever import context_from_sources


def prompt(context, question):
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


def generate_answer(question, context, tokenizer, model):
    prompt_text = prompt(context, question)
    # device = model.device
    messages = [{"role": "user", "content": prompt_text}]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        enable_thinking=False,
        return_dict=True
    )

    input_len = inputs["input_ids"].shape[1]
    max_new_tokens = 250
    context_limit = model.config.max_position_embeddings
    max_input_tokens = context_limit - max_new_tokens
    print(f"input tokens: {input_len}; model input budget: {max_input_tokens}")

    if input_len > max_input_tokens:
        raise ValueError(f"Prompt has {input_len} tokens; input limit is {max_input_tokens}. reduce k.")
    inputs = inputs.to(model.device)
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)
    generated = outputs[0][input_len:]
    return tokenizer.decode(generated, skip_special_tokens=True)


def load_model():
    torch.set_num_threads(4)
    model_name = "Qwen/Qwen3-0.6B"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    return tokenizer, model


def answer(question, k, method="bm25"):
    context, _ = retrieve(question, k, method=method)
    tokenizer, model = load_model()

    return generate_answer(question, context, tokenizer, model)


def answer_dataset(student_search_results_path, save_directory):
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


def cli_answer_dataset(student_search_results_path, save_directory):
    output_path = answer_dataset(student_search_results_path, save_directory)
    if not output_path:
        return
    print(f"Saved student_search_results_and_answer to {output_path}")
