# app/student_model/student_postprocess.py
from typing import Dict, Any
import re

OBJECT_ALIASES = {
    "moto": "motorcycle",
    "la moto": "motorcycle",
    "une moto": "motorcycle",
    "motorbike": "motorcycle",

    "velo": "bicycle",
    "vélo": "bicycle",
    "bike": "bicycle",
    "bicycle": "bicycle",

    "casque": "helmet",
    "le casque": "helmet",
    "un casque": "helmet",
    "helmet": "helmet",
    "hat": "helmet",

    "veste": "jacket",
    "la veste": "jacket",
    "une veste": "jacket",
    "blouson": "jacket",
    "le blouson": "jacket",
    "jacket": "jacket",
    "coat": "jacket",

    "pantalon": "pants",
    "le pantalon": "pants",
    "un pantalon": "pants",
    "jeans": "pants",
    "pants": "pants",

    "gant": "gloves",
    "gants": "gloves",
    "le gant": "gloves",
    "les gants": "gloves",
    "des gants": "gloves",
    "glove": "gloves",
    "gloves": "gloves",

    "personne": "person",
    "humain": "person",
    "personne humaine": "person",
    "person": "person",
    "human": "person",
}

HEX_TO_COLOR = {
    "#0000ff": "blue",
    "#ff0000": "red",
    "#00ff00": "green",
    "#ffff00": "yellow",
    "#000000": "black",
    "#ffffff": "white",
    "#ff5733": "orange",
    "#ff69b4": "pink",
}

COLOR_WORDS = {
    "bleu": "blue",
    "bleue": "blue",
    "bleus": "blue",
    "bleues": "blue",
    "blue": "blue",

    "rouge": "red",
    "rouges": "red",
    "red": "red",

    "vert": "green",
    "verte": "green",
    "verts": "green",
    "vertes": "green",
    "green": "green",

    "jaune": "yellow",
    "jaunes": "yellow",
    "yellow": "yellow",

    "noir": "black",
    "noire": "black",
    "noirs": "black",
    "noires": "black",
    "black": "black",

    "blanc": "white",
    "blanche": "white",
    "blancs": "white",
    "blanches": "white",
    "white": "white",

    "orange": "orange",
    "oranges": "orange",

    "rose": "pink",
    "roses": "pink",
    "pink": "pink",
}


def clean_text(text: str) -> str:
    t = text.lower().strip()
    t = re.sub(r"[^\w\s#-]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def normalize_object_label(text: str) -> str:
    t = clean_text(text)

    if t in OBJECT_ALIASES:
        return OBJECT_ALIASES[t]

    t2 = re.sub(r"^(le|la|les|un|une|des)\s+", "", t).strip()
    if t2 in OBJECT_ALIASES:
        return OBJECT_ALIASES[t2]

    return t2


def normalize_color_label(text: str) -> str:
    t = clean_text(text)

    if t in COLOR_WORDS:
        return COLOR_WORDS[t]

    if t in HEX_TO_COLOR:
        return HEX_TO_COLOR[t]

    return t


def extract_requested_object(text: str):
    t = clean_text(text)

    if t in OBJECT_ALIASES:
        return OBJECT_ALIASES[t]

    for k in sorted(OBJECT_ALIASES.keys(), key=len, reverse=True):
        if k in t:
            return OBJECT_ALIASES[k]

    for v in ["helmet", "jacket", "pants", "motorcycle", "gloves", "person", "bicycle"]:
        if v in t:
            return v

    return None


def extract_requested_color(text: str):
    t = clean_text(text)

    if t in COLOR_WORDS:
        return COLOR_WORDS[t]

    for k in sorted(COLOR_WORDS.keys(), key=len, reverse=True):
        if k in t:
            return COLOR_WORDS[k]

    if t in HEX_TO_COLOR:
        return HEX_TO_COLOR[t]

    return None


def looks_like_greeting(text: str) -> bool:
    t = clean_text(text)
    return t in {"salut", "bonjour", "hello", "hi", "bonsoir"}


def wants_recolor(text: str) -> bool:
    t = clean_text(text)
    return any(x in t for x in [
        "couleur",
        "color",
        "recolor",
        "recolore",
        "changer la couleur",
        "change la couleur",
        "mettre en",
        "mets en",
        "rendre en",
    ])


def wants_remove(text: str) -> bool:
    t = clean_text(text)
    return any(x in t for x in ["supprime", "enleve", "enlève", "retire", "remove", "delete"])


def normalize_student_plan(dm_out: Dict[str, Any], user_text: str = "") -> Dict[str, Any]:
    if not isinstance(dm_out, dict):
        return {"mode": "chat", "text": "Réponse invalide du modèle."}

    requested_object = extract_requested_object(user_text)
    requested_color = extract_requested_color(user_text)

    if looks_like_greeting(user_text):
        return {
            "mode": "chat",
            "text": "Bonjour ! Je peux t'aider à modifier l'image avec GIMP."
        }

    mode = dm_out.get("mode")
    if mode not in {"plan", "chat", "ask"}:
        return {"mode": "chat", "text": "Je n'ai pas compris correctement la demande."}

    if wants_recolor(user_text) and requested_color is None:
        return {
            "mode": "ask",
            "text": "Quelle couleur veux-tu appliquer ?",
            "slot": "color"
        }

    if wants_remove(user_text) and mode == "plan":
        actions = dm_out.get("plan", {}).get("actions", [])
        if len(actions) == 1 and actions[0].get("action") == "object.remove":
            params = actions[0].get("params", {})
            if not params and requested_object is not None:
                return {
                    "mode": "plan",
                    "plan": {
                        "actions": [
                            {
                                "action": "object.remove",
                                "params": {"object": requested_object}
                            }
                        ]
                    }
                }

    if mode != "plan":
        return dm_out

    plan = dm_out.get("plan", {})
    actions = plan.get("actions", [])
    fixed_actions = []

    for act in actions:
        if not isinstance(act, dict):
            continue

        name = act.get("action")
        params = act.get("params", {})
        if not isinstance(params, dict):
            params = {}

        if name == "object.recolor":
            if "contrast" in params:
                fixed_actions.append({
                    "action": "color.contrast",
                    "params": {
                        "level": "increase" if float(params["contrast"]) >= 1 else "decrease",
                        "amount": 50
                    }
                })
                continue

            if {"red", "green", "blue"}.issubset(set(params.keys())):
                fixed_actions.append({
                    "action": "effect.blur",
                    "params": {"intensity": 50}
                })
                continue

            if "color" in params and isinstance(params["color"], str):
                params["color"] = normalize_color_label(params["color"])

            if "object" not in params and requested_object is not None:
                params["object"] = requested_object

            if "object" in params and isinstance(params["object"], str):
                params["object"] = normalize_object_label(params["object"])

            if "color" not in params and requested_color is not None:
                params["color"] = requested_color

            fixed_actions.append({
                "action": "object.recolor",
                "params": params
            })
            continue

        if name == "effect.blur" and wants_recolor(user_text):
            if requested_object is not None and requested_color is not None:
                fixed_actions.append({
                    "action": "object.recolor",
                    "params": {
                        "object": requested_object,
                        "color": requested_color
                    }
                })
                continue

        if name == "object.remove":
            if "id" in params and "object" not in params:
                obj = str(params["id"]).lower().strip()
                params["object"] = normalize_object_label(obj)
                params.pop("id", None)

            if "object" not in params and requested_object is not None:
                params["object"] = requested_object

            if "object" in params and isinstance(params["object"], str):
                params["object"] = normalize_object_label(params["object"])

            fixed_actions.append({
                "action": "object.remove",
                "params": params
            })
            continue

        if name == "effect.blur":
            if not params:
                params = {"intensity": 50}

            fixed_actions.append({
                "action": "effect.blur",
                "params": params
            })
            continue

        if "object" in params and isinstance(params["object"], str):
            params["object"] = normalize_object_label(params["object"])

        if "color" in params and isinstance(params["color"], str):
            params["color"] = normalize_color_label(params["color"])

        fixed_actions.append({
            "action": name,
            "params": params
        })

    return {
        "mode": "plan",
        "plan": {
            "actions": fixed_actions
        }
    }