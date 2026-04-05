# run_cli.py
import json
import base64
import io
import requests
from PIL import Image
import torch

from app.student_model.student_agent import StudentGimpAgent

from app.student_model.student_postprocess import (
    normalize_student_plan,
    normalize_object_label,
    normalize_color_label,
    clean_text,
)
from app.executor.gimp_executor import GimpExecutor, ExecContext
from app.executor.ir_translator import IRTranslator

print("🧠 DEVICE CHECK:", "CUDA" if torch.cuda.is_available() else "CPU")

VISION_AGENT_CARD_URL = "http://localhost:8000/.well-known/agent-card.json"


def discover_vision_agent():
    r = requests.get(VISION_AGENT_CARD_URL, timeout=5)
    r.raise_for_status()
    return r.json()


def load_image_b64(image_path: str):
    with Image.open(image_path).convert("RGB") as img:
        w, h = img.size
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return b64, w, h


def inject_slot_into_plan(plan_executor: dict, slot: str, value: str) -> dict:
    """
    Injecte la réponse utilisateur dans le plan executor déjà traduit.
    """
    if not isinstance(plan_executor, dict):
        return plan_executor

    actions = plan_executor.get("actions", [])
    if not actions:
        return plan_executor

    value = value.strip()

    if slot == "object":
        value = normalize_object_label(value)
    elif slot == "color":
        value = normalize_color_label(value)

    for act in actions:
        if not isinstance(act, dict):
            continue
        params = act.get("params", {})
        if not isinstance(params, dict):
            params = {}
            act["params"] = params
        params[slot] = value

    return plan_executor


def main():
    IMAGE_PATH = "/home/el-ismaiyly/Images/MO.jpg"

    vision_agent = discover_vision_agent()
    print("👁️ Vision agent:", vision_agent.get("name", "vision-agent"))

    image_b64, W, H = load_image_b64(IMAGE_PATH)
    print(f"🖼️ Image chargée: {IMAGE_PATH} ({W}x{H})")

    ctx = ExecContext(
        image_path=IMAGE_PATH,
        image_b64=image_b64,
        image_width=W,
        image_height=H,
        vision_agent=vision_agent
    )

    dm = StudentGimpAgent()
    translator = IRTranslator()
    executor = GimpExecutor()

    pending_plan_executor = None
    pending_slot = None

    print("🧠 STUDENT + PostProcess + Translator + Executor + Vision + GIMP")
    print("Tape 'quit' pour sortir")
    print("-" * 60)

    while True:
        # ---------------------------------------------------------
        # 1) Si un slot manque, on le demande puis on relance direct
        # ---------------------------------------------------------
        if pending_plan_executor is not None and pending_slot is not None:
            ans = input("🧑‍💻 > ").strip()
            if ans.lower() in ("quit", "exit", "q"):
                break

            pending_plan_executor = inject_slot_into_plan(
                pending_plan_executor,
                pending_slot,
                ans
            )

            print(f"ℹ️ {pending_slot} normalisé et injecté:", ans)
            print("🔄 IR Executor (complété):")
            print(json.dumps(pending_plan_executor, indent=2, ensure_ascii=False))

            result = executor.run(pending_plan_executor, ctx)

            if result.get("type") == "ask":
                pending_slot = result.get("slot") or "object"
                question = result.get("text") or "Tu peux préciser ?"
                print("🤖", question)
                continue

            if result.get("type") == "error":
                print("❌ ERROR:", json.dumps(result, indent=2, ensure_ascii=False))
                pending_plan_executor = None
                pending_slot = None
                continue

            print("✅ DONE:", json.dumps(result.get("gimp", {}), indent=2, ensure_ascii=False))
            print("-" * 60)

            pending_plan_executor = None
            pending_slot = None
            continue

        # ---------------------------------------------------------
        # 2) Interaction normale
        # ---------------------------------------------------------
        user_text = input("🧑‍💻 > ").strip()
        if user_text.lower() in ("quit", "exit", "q"):
            break

        # 1) Student
        dm_out = dm.handle(user_text, ctx={})

        # 2) Normalisation / post-traitement
        dm_out = normalize_student_plan(dm_out, user_text)

        if dm_out.get("mode") == "chat":
            print("🤖", dm_out.get("text", ""))
            continue

        if dm_out.get("mode") == "ask":
            print("🤖", dm_out.get("text", "Tu peux préciser ?"))
            pending_slot = dm_out.get("slot") or "object"

            requested_object = normalize_object_label(user_text)
            if requested_object == clean_text(user_text):
                requested_object = None

            requested_color = normalize_color_label(user_text)
            if requested_color == clean_text(user_text):
                requested_color = None

            params = {}
            if requested_object:
                params["object"] = requested_object
            if requested_color:
                params["color"] = requested_color

            pending_plan_executor = {
                "actions": [
                    {
                        "action": "object.recolor",
                        "params": params
                    }
                ]
            }
            continue
        if dm_out.get("mode") != "plan":
            print("❌ DM output inattendu:", dm_out)
            continue

        # 3) Plan IR V3
        plan_v3 = dm_out["plan"]
        print("📦 IR V3:")
        print(json.dumps(plan_v3, indent=2, ensure_ascii=False))

        # 4) Traduction IR V3 -> IR Executor
        plan_executor = translator.translate(plan_v3)
        print("🔄 IR Executor (traduit):")
        print(json.dumps(plan_executor, indent=2, ensure_ascii=False))

        # 5) Exécution (Vision + GIMP)
        result = executor.run(plan_executor, ctx)

        if result.get("type") == "ask":
            pending_plan_executor = plan_executor
            pending_slot = result.get("slot") or "object"
            question = result.get("text") or "Tu peux préciser ?"
            print("🤖", question)
            continue

        if result.get("type") == "error":
            print("❌ ERROR:", json.dumps(result, indent=2, ensure_ascii=False))
            continue

        print("✅ DONE:", json.dumps(result.get("gimp", {}), indent=2, ensure_ascii=False))
        print("-" * 60)


if __name__ == "__main__":
    main()