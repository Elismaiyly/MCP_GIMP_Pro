import json
import random
from typing import List, Dict, Any

from app.agent.dialog_llm_v3 import DialogLLMAgentV3

OUTPUT_PATH = "dataset_v5_full_gimp_5000.jsonl"
SEED = 42
TARGET_TOTAL = 5000

dm = DialogLLMAgentV3()


# ============================================================
# VOCABULAIRE
# ============================================================

OBJECTS_FR = ["casque", "veste", "pantalon", "moto", "gants"]
OBJECTS_EN = ["helmet", "jacket", "pants", "motorcycle", "gloves"]

COLORS_FR = ["rouge", "bleu", "vert", "jaune", "noir", "blanc", "orange", "rose"]
COLORS_EN = ["red", "blue", "green", "yellow", "black", "white", "orange", "pink"]

POSITIONS_FR = ["à gauche", "à droite", "en haut", "en bas", "au centre"]
POSITIONS_EN = ["to the left", "to the right", "at the top", "at the bottom", "in the center"]


# ============================================================
# TEACHER
# ============================================================

def call_teacher(instruction: str) -> Dict[str, Any]:
    return dm.handle(instruction, ctx={})


# ============================================================
# VALIDATION
# ============================================================

def is_valid_output(output: Dict[str, Any]) -> bool:
    if not isinstance(output, dict):
        return False

    mode = output.get("mode")
    if mode not in {"chat", "ask", "plan"}:
        return False

    if mode == "chat":
        return isinstance(output.get("text"), str)

    if mode == "ask":
        return isinstance(output.get("text"), str)

    if mode == "plan":
        plan = output.get("plan")
        if not isinstance(plan, dict):
            return False

        actions = plan.get("actions")
        if not isinstance(actions, list) or len(actions) == 0:
            return False

        for act in actions:
            if not isinstance(act, dict):
                return False
            if not isinstance(act.get("action"), str):
                return False
            if not isinstance(act.get("params", {}), dict):
                return False

        return True

    return False


def simplify_output(output: Dict[str, Any]) -> Dict[str, Any]:
    mode = output.get("mode")

    if mode == "plan":
        return {
            "mode": "plan",
            "plan": output.get("plan", {})
        }

    if mode == "ask":
        out = {
            "mode": "ask",
            "text": output.get("text", "")
        }
        if "slot" in output:
            out["slot"] = output["slot"]
        return out

    if mode == "chat":
        return {
            "mode": "chat",
            "text": output.get("text", "")
        }

    return output


def dedupe_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# ============================================================
# GÉNÉRATION PAR FAMILLES
# ============================================================

def gen_object_editing(n: int) -> List[str]:
    prompts = []

    recolor_fr = [
        "rendre la couleur du {obj} en {color}",
        "change la couleur du {obj} en {color}",
        "mets le {obj} en {color}",
        "mets le {obj} en {color} sans toucher au fond",
    ]
    recolor_en = [
        "change the color of the {obj} to {color}",
        "make the {obj} {color}",
        "recolor the {obj} in {color}",
        "recolor the {obj} without changing the background",
    ]

    remove_fr = [
        "supprime le {obj}",
        "enlève le {obj}",
        "retire le {obj}",
    ]
    remove_en = [
        "remove the {obj}",
        "delete the {obj}",
    ]

    move_fr = [
        "déplace le {obj} {pos}",
        "mets le {obj} {pos}",
    ]
    move_en = [
        "move the {obj} {pos}",
    ]

    rotate_fr = [
        "fais pivoter le {obj}",
        "tourne le {obj}",
    ]
    rotate_en = [
        "rotate the {obj}",
    ]

    resize_fr = [
        "agrandis le {obj}",
        "réduis la taille du {obj}",
    ]
    resize_en = [
        "resize the {obj}",
        "make the {obj} bigger",
        "make the {obj} smaller",
    ]

    duplicate_fr = [
        "duplique le {obj}",
        "copie le {obj}",
    ]
    duplicate_en = [
        "duplicate the {obj}",
        "copy the {obj}",
    ]

    out = []

    for _ in range(n):
        lang = random.choice(["fr", "en"])
        task = random.choice(["recolor", "remove", "move", "rotate", "resize", "duplicate"])

        if lang == "fr":
            obj = random.choice(OBJECTS_FR)
            color = random.choice(COLORS_FR)
            pos = random.choice(POSITIONS_FR)

            if task == "recolor":
                out.append(random.choice(recolor_fr).format(obj=obj, color=color))
            elif task == "remove":
                out.append(random.choice(remove_fr).format(obj=obj))
            elif task == "move":
                out.append(random.choice(move_fr).format(obj=obj, pos=pos))
            elif task == "rotate":
                out.append(random.choice(rotate_fr).format(obj=obj))
            elif task == "resize":
                out.append(random.choice(resize_fr).format(obj=obj))
            elif task == "duplicate":
                out.append(random.choice(duplicate_fr).format(obj=obj))
        else:
            obj = random.choice(OBJECTS_EN)
            color = random.choice(COLORS_EN)
            pos = random.choice(POSITIONS_EN)

            if task == "recolor":
                out.append(random.choice(recolor_en).format(obj=obj, color=color))
            elif task == "remove":
                out.append(random.choice(remove_en).format(obj=obj))
            elif task == "move":
                out.append(random.choice(move_en).format(obj=obj, pos=pos))
            elif task == "rotate":
                out.append(random.choice(rotate_en).format(obj=obj))
            elif task == "resize":
                out.append(random.choice(resize_en).format(obj=obj))
            elif task == "duplicate":
                out.append(random.choice(duplicate_en).format(obj=obj))

    return out


def gen_color_adjustments(n: int) -> List[str]:
    families = [
        "augmente la luminosité",
        "baisse la luminosité",
        "augmente légèrement la luminosité",
        "baisse un peu la luminosité",
        "increase brightness",
        "decrease brightness",
        "make the image brighter",
        "make the image darker",

        "augmente le contraste",
        "baisse le contraste",
        "augmente un peu le contraste",
        "increase contrast",
        "decrease contrast",

        "augmente la saturation",
        "baisse la saturation",
        "augmente légèrement la saturation",
        "increase saturation",
        "decrease saturation",

        "rends l'image plus chaude",
        "rends l'image plus froide",
        "make the image warmer",
        "make the image cooler",

        "augmente la vibrance",
        "baisse la vibrance",
        "increase vibrance",
        "decrease vibrance",
    ]
    return [random.choice(families) for _ in range(n)]


def gen_filters_fx_weather_beauty(n: int) -> List[str]:
    families = [
        "ajoute du flou",
        "floute l'image",
        "floute légèrement l'image",
        "blur the image",
        "apply blur",
        "apply a slight blur",
        "mets un flou gaussien",

        "accentue l'image",
        "augmente la netteté",
        "sharpen the image",
        "make the image sharper",

        "ajoute du bruit",
        "mets du bruit",
        "add noise",

        "ajoute un effet vintage",
        "mets un effet sépia",
        "mets l'image en noir et blanc",
        "ajoute un effet cinematic",
        "ajoute un effet hdr",
        "apply a vintage filter",
        "make the image sepia",
        "make the image black and white",
        "apply a cinematic effect",
        "apply an hdr effect",

        "ajoute de la pluie",
        "ajoute de la neige",
        "ajoute du brouillard",
        "add rain effect",
        "add snow effect",
        "add fog effect",

        "lisse la peau",
        "adoucis la peau",
        "smooth the skin",

        "ajoute un effet bokeh",
        "add a bokeh effect",
    ]
    return [random.choice(families) for _ in range(n)]


def gen_transforms(n: int) -> List[str]:
    families = [
        "retourne l'image horizontalement",
        "retourne l'image verticalement",
        "flip the image horizontally",
        "flip the image vertically",

        "tourne l'image",
        "fais pivoter l'image",
        "rotate the image",

        "recadre l'image",
        "recadre l'image à gauche",
        "recadre l'image au centre",
        "crop the image",
        "crop the left side of the image",

        "redimensionne l'image",
        "agrandis l'image",
        "réduis l'image",
        "scale the image",
        "resize the image",
    ]
    return [random.choice(families) for _ in range(n)]


def gen_multi_actions(n: int) -> List[str]:
    atoms = []
    atoms.extend(gen_object_editing(600))
    atoms.extend(gen_color_adjustments(500))
    atoms.extend(gen_filters_fx_weather_beauty(500))
    atoms.extend(gen_transforms(400))
    atoms = dedupe_keep_order(atoms)

    connectors = [" et ", " puis ", " and ", " and then "]
    out = []

    for _ in range(n):
        a, b = random.sample(atoms, 2)
        out.append(a + random.choice(connectors) + b)

    return out


def gen_ask_chat(n_ask: int, n_chat: int) -> List[str]:
    ask = [
        "change la couleur",
        "supprime l'objet",
        "enlève ça",
        "remove the object",
        "change the color",
        "fais quelque chose de joli",
        "améliore l'image",
        "make it better",
        "add an effect",
    ]

    chat = [
        "bonjour",
        "salut",
        "hello",
        "que peux-tu faire",
        "help me",
        "tu peux faire quoi",
        "hi",
    ]

    out = []
    for _ in range(n_ask):
        out.append(random.choice(ask))
    for _ in range(n_chat):
        out.append(random.choice(chat))
    return out


def generate_prompts_balanced() -> List[str]:
    prompts = []
    prompts.extend(gen_object_editing(1200))
    prompts.extend(gen_color_adjustments(900))
    prompts.extend(gen_filters_fx_weather_beauty(900))
    prompts.extend(gen_transforms(700))
    prompts.extend(gen_multi_actions(900))
    prompts.extend(gen_ask_chat(200, 200))

    prompts = dedupe_keep_order(prompts)
    random.shuffle(prompts)
    return prompts[:TARGET_TOTAL]


# ============================================================
# BUILD DATASET
# ============================================================

def build_dataset() -> List[Dict[str, Any]]:
    prompts = generate_prompts_balanced()
    dataset = []

    n_ok = 0
    n_skip = 0

    print(f"Nombre total de prompts à traiter : {len(prompts)}")

    for i, prompt in enumerate(prompts, start=1):
        try:
            teacher_out = call_teacher(prompt)

            if not is_valid_output(teacher_out):
                n_skip += 1
            else:
                dataset.append({
                    "instruction": prompt,
                    "output": simplify_output(teacher_out)
                })
                n_ok += 1

            if i % 100 == 0:
                print(f"[{i}/{len(prompts)}] ok={n_ok} skip={n_skip}")

        except Exception as e:
            n_skip += 1
            if i % 100 == 0:
                print(f"[{i}/{len(prompts)}] ok={n_ok} skip={n_skip} | dernière erreur: {e}")

    print(f"\nRésumé final: ok={n_ok}, skip={n_skip}")
    return dataset


def save_jsonl(dataset: List[Dict[str, Any]], path: str = OUTPUT_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for item in dataset:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    random.seed(SEED)
    data = build_dataset()
    save_jsonl(data, OUTPUT_PATH)
    print(f"\n✅ Dataset V5 généré : {len(data)} exemples dans {OUTPUT_PATH}")