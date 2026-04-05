import json
from typing import Dict, Any, List

INPUT_PATH = "dataset_v4_full_gimp_1500.jsonl"
OUTPUT_PATH = "dataset_v4_clean.jsonl"

ALLOWED_ACTIONS = {
    "object.remove",
    "object.recolor",
    "object.duplicate",
    "object.move",
    "object.resize",
    "object.rotate",
    "object.isolate",
    "object.replace",

    "effect.blur",
    "effect.sharpen",
    "effect.noise",

    "filter.vintage",
    "filter.sepia",
    "filter.black_white",
    "filter.cinematic",
    "filter.hdr",

    "color.brightness",
    "color.contrast",
    "color.saturation",
    "color.temperature",
    "color.vibrance",

    "weather.rain",
    "weather.snow",
    "weather.fog",

    "beauty.smooth_skin",

    "fx.bokeh",

    "transform.flip",
    "transform.rotate",
    "transform.scale",
    "transform.crop",

    "background.remove",
    "background.replace",

    "text.add",
    "shape.draw",
    "shape.frame",
}

ACTION_REWRITE = {
    "gimp.transform.rotate": "transform.rotate",
    "gimp.transform.flip": "transform.flip",
    "gimp.transform.scale": "transform.scale",
    "gimp.transform.crop": "transform.crop",

    "gimp.filter.gaussian_blur": "effect.blur",
    "gimp.filter.sharpen": "effect.sharpen",
    "gimp.filter.add_noise": "effect.noise",

    "gimp.adjust.brightness_contrast": "color.brightness",
    "gimp.adjust.hue_saturation": "color.saturation",

    "effect.temperature": "color.temperature",
    "effect.vibrance": "color.vibrance",
    "effect.bokeh": "fx.bokeh",
    "effect.sepia": "filter.sepia",
    "effect.hdr": "filter.hdr",

    "image.resize": "transform.scale",
    "color.recolor": "object.recolor",
    "color.vibrancy": "color.vibrance",
}

def normalize_action_name(name: str) -> str:
    return ACTION_REWRITE.get(name, name)
from typing import Optional
def clean_output(output: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    mode = output.get("mode")

    if mode == "chat":
        text = output.get("text", "")
        return {"mode": "chat", "text": text}

    if mode == "ask":
        out = {"mode": "ask", "text": output.get("text", "")}
        if "slot" in output:
            out["slot"] = output["slot"]
        return out

    if mode != "plan":
        return None

    plan = output.get("plan", {})
    actions = plan.get("actions", [])
    if not isinstance(actions, list) or not actions:
        return None

    clean_actions: List[Dict[str, Any]] = []
    for act in actions:
        if not isinstance(act, dict):
            continue
        name = act.get("action")
        params = act.get("params", {})
        if not isinstance(name, str) or not isinstance(params, dict):
            continue

        name = normalize_action_name(name)
        if name not in ALLOWED_ACTIONS:
            continue

        clean_actions.append({
            "action": name,
            "params": params
        })

    if not clean_actions:
        return None

    return {
        "mode": "plan",
        "plan": {
            "actions": clean_actions
        }
    }

def main():
    kept = 0
    dropped = 0

    with open(INPUT_PATH, "r", encoding="utf-8") as fin, \
         open(OUTPUT_PATH, "w", encoding="utf-8") as fout:

        for line in fin:
            item = json.loads(line)
            instruction = item.get("instruction", "")
            output = item.get("output", {})

            clean = clean_output(output)
            if clean is None:
                dropped += 1
                continue

            fout.write(json.dumps({
                "instruction": instruction,
                "output": clean
            }, ensure_ascii=False) + "\n")
            kept += 1

    print(f"kept={kept}")
    print(f"dropped={dropped}")
    print(f"saved -> {OUTPUT_PATH}")

if __name__ == "__main__":
    main()