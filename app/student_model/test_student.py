import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LORA_PATH = "/home/el-ismaiyly/gimp-mcp/app/student_model/qwen_gimp_student_lora_colab"

SYSTEM_PROMPT = (
    'You are a structured GIMP editing agent. '
    'You must answer with valid JSON only. '
    'The JSON schema is: '
    '{"mode":"chat|ask|plan","text":"...","slot":"...","plan":{"actions":[{"action":"...","params":{}}]}}'
)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)

print("Loading base model...")
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    trust_remote_code=True,
    dtype="auto"
)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(model, LORA_PATH)
model.eval()


def ask(prompt: str):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt}
    ]

    if hasattr(tokenizer, "apply_chat_template"):
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
    else:
        text = f"system: {SYSTEM_PROMPT}\nuser: {prompt}\nassistant:"

    inputs = tokenizer(text, return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )

    result = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if "assistant" in result:
        result = result.split("assistant", 1)[-1].strip()

    print("\n--- OUTPUT ---")
    print(result)
    print("--------------\n")


if __name__ == "__main__":
    while True:
        p = input(">>> ").strip()
        if p.lower() in {"quit", "exit", "q"}:
            break
        ask(p)