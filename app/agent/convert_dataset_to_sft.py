import json

INPUT_PATH = "dataset_v4_clean.jsonl"
OUTPUT_PATH = "dataset_v4_sft.jsonl"

SYSTEM_PROMPT = (
    "You are a structured GIMP editing agent. "
    "You must answer with valid JSON only. "
    "The JSON schema is: "
    '{"mode":"chat|ask|plan","text":"...","slot":"...","plan":{"actions":[{"action":"...","params":{}}]}}'
)

def main():
    n = 0
    with open(INPUT_PATH, "r", encoding="utf-8") as fin, \
         open(OUTPUT_PATH, "w", encoding="utf-8") as fout:

        for line in fin:
            item = json.loads(line)
            instruction = item["instruction"]
            output = item["output"]

            sample = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": instruction},
                    {"role": "assistant", "content": json.dumps(output, ensure_ascii=False)}
                ]
            }
            fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
            n += 1

    print(f"saved {n} samples -> {OUTPUT_PATH}")

if __name__ == "__main__":
    main()