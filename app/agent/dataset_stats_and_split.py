import json
import random
from collections import Counter, defaultdict

DATASET_PATH = "/home/el-ismaiyly/gimp-mcp/dataset_v4_full_gimp_1500.jsonl"

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1


def load_dataset(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data


def compute_stats(data):
    mode_counter = Counter()
    action_counter = Counter()
    multi_action_count = 0

    for item in data:
        output = item.get("output", {})
        mode = output.get("mode", "unknown")

        mode_counter[mode] += 1

        if mode == "plan":
            actions = output.get("plan", {}).get("actions", [])
            if len(actions) > 1:
                multi_action_count += 1

            for act in actions:
                action_name = act.get("action")
                if action_name:
                    action_counter[action_name] += 1

    return mode_counter, action_counter, multi_action_count


def split_dataset(data):
    random.shuffle(data)

    n = len(data)

    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    train = data[:n_train]
    val = data[n_train:n_train + n_val]
    test = data[n_train + n_val:]

    return train, val, test


def save_jsonl(data, path):
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    print("Loading dataset...")
    data = load_dataset(DATASET_PATH)

    print(f"Total samples: {len(data)}")

    print("\nComputing stats...")
    mode_counter, action_counter, multi_action_count = compute_stats(data)

    print("\n===== MODE DISTRIBUTION =====")
    for k, v in mode_counter.items():
        print(f"{k}: {v}")

    print("\n===== ACTION DISTRIBUTION =====")
    for k, v in action_counter.most_common():
        print(f"{k}: {v}")

    print(f"\nMulti-action samples: {multi_action_count}")

    print("\nSplitting dataset...")
    train, val, test = split_dataset(data)

    print(f"Train: {len(train)}")
    print(f"Val: {len(val)}")
    print(f"Test: {len(test)}")

    save_jsonl(train, "train.jsonl")
    save_jsonl(val, "val.jsonl")
    save_jsonl(test, "test.jsonl")

    print("\n✅ Done.")


if __name__ == "__main__":
    main()