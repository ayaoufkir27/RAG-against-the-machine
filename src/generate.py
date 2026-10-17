from transformers import AutoTokenizer, AutoModelForCausalLM
from .retriever import search, prompt
import torch


def answer(question, k=3):
    context, _ = search(question, k)
    prompt_text = prompt(context, question)

    torch.set_num_threads(4)
    model_name = "Qwen/Qwen3-0.6B"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    messages = [{"role": "user", "content": prompt_text}]

    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", enable_thinking=False, return_dict=True).to(device)
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=128)

    input_len = inputs["input_ids"].shape[1]
    answer = outputs[0][input_len:]
    # print(tokenizer.decode(outputs[0]))
    print(tokenizer.decode(answer, skip_special_tokens=True))
