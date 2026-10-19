from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from pathlib import Path
from tqdm import tqdm
from .retriever import search, prompt
from .models import StudentSearchResults, StudentSearchResultsAndAnswer, MinimalAnswer
from .retriever import context_from_sources


def generate_answer(question, context, tokenizer, model):
    prompt_text = prompt(context, question)
    device = model.device

    messages = [{"role": "user", "content": prompt_text}]
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", enable_thinking=False, return_dict=True).to(device)
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=250)

    input_len = inputs["input_ids"].shape[1]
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


def answer(question, k=3):
    context, _ = search(question, k)
    tokenizer, model = load_model()

    return generate_answer(question, context, tokenizer, model)


# def context_from_sources(sources):
#     context = ""
#     for n, source in enumerate(sources, start=1):
#         text = Path(source.file_path).read_text(encoding="utf-8")
#         start = source.first_character_index
#         end = source.last_character_index
#         context += f"Source {n}: {source.file_path}\n"
#         context += text[start:end]
#         context += "\n\n"
    
#     return context


def answer_dataset(student_search_results_path, save_directory):
    results = StudentSearchResults.model_validate_json(Path(student_search_results_path).read_text())

    tokenizer, model = load_model()
    answers = []
    for result in tqdm(results.search_results, desc="Generating answers"):
        context = context_from_sources(result.retrieved_sources)
        question = result.question
        answer = generate_answer(question, context, tokenizer, model)
        result = MinimalAnswer(question_id=result.question_id, question=question, retrieved_sources=result.retrieved_sources, answer=answer)
        answers.append(result)
    
    results_and_answers = StudentSearchResultsAndAnswer(search_results=answers, k=results.k)
    save_dir = Path(save_directory)
    save_dir.mkdir(parents=True, exist_ok=True)
    output_path = save_dir / Path(student_search_results_path).name
    output_path.write_text(results_and_answers.model_dump_json(indent=2), encoding="utf-8")

    print(f"Saved student_search_results_and_answer to {output_path}")
