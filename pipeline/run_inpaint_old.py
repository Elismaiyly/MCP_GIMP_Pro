#!/usr/bin/env python3
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------
# Utils
# --------------------------------------------------
def die(msg):
    raise SystemExit(f"❌ {msg}")

def info(msg):
    print(f"ℹ️  {msg}")

def ok(msg):
    print(f"✅ {msg}")


# --------------------------------------------------
# Mask utils
# --------------------------------------------------
def ensure_binary_mask(mask_gray: np.ndarray) -> np.ndarray:
    _, mask_bin = cv2.threshold(mask_gray, 127, 255, cv2.THRESH_BINARY)

    white = int(np.sum(mask_bin == 255))
    black = int(np.sum(mask_bin == 0))
    info(f"Masque binaire: blancs={white} noirs={black}")

    if white == 0:
        info("Masque vide → inversion automatique")
        mask_bin = 255 - mask_bin
        white = int(np.sum(mask_bin == 255))
        info(f"Après inversion: blancs={white}")

    if white == 0:
        die("Masque toujours vide après inversion")

    return mask_bin


# --------------------------------------------------
# LaMa output detection (ROBUSTE)
# --------------------------------------------------
def find_best_output_png(outdir: Path) -> Path:
    pngs = sorted(outdir.rglob("*.png"))

    # éliminer les masques
    candidates = [p for p in pngs if "mask" not in p.name.lower()]

    if not candidates:
        info("⚠️ Aucun PNG image détecté, contenu réel :")
        for p in outdir.rglob("*"):
            print("   ", p)
        die("LaMa n’a généré aucune image exploitable")

    candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
    return candidates[0]


# --------------------------------------------------
# MAIN
# --------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--out", required=True)

    ap.add_argument("--lama_python", default="/home/el-ismaiyly/gimp-mcp/lama/venv/bin/python")
    ap.add_argument("--predict", default="/home/el-ismaiyly/gimp-mcp/lama/lama/bin/predict.py")
    ap.add_argument("--model_path", default="/home/el-ismaiyly/gimp-mcp/lama/models/big-lama")
    ap.add_argument("--device", default="cpu")

    args = ap.parse_args()

    image_path = Path(args.image)
    mask_path  = Path(args.mask)
    out_path   = Path(args.out)

    if not image_path.exists():
        die(f"Image introuvable: {image_path}")
    if not mask_path.exists():
        die(f"Masque introuvable: {mask_path}")

    img = cv2.imread(str(image_path))
    if img is None:
        die("Impossible de lire l’image")
    h, w = img.shape[:2]
    info(f"Image: {w}x{h}")

    mask_gray = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask_gray is None:
        die("Impossible de lire le masque")

    if mask_gray.shape != (h, w):
        info("Redimensionnement du masque")
        mask_gray = cv2.resize(mask_gray, (w, h), interpolation=cv2.INTER_NEAREST)

    mask_bin = ensure_binary_mask(mask_gray)

    # 🔥 Agrandissement du masque (IMPORTANT)
    expand_px = 260
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (expand_px, expand_px))
    mask_bin = cv2.dilate(mask_bin, kernel)
    info(f"Masque agrandi de {expand_px}px")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        indir = tmp / "indir"
        outdir = tmp / "outdir"
        indir.mkdir()
        outdir.mkdir()

        cv2.imwrite(str(indir / "img.png"), img)
        cv2.imwrite(str(indir / "img_mask001.png"), mask_bin)

        info("▶ Lancement LaMa")
        cmd = [
            args.lama_python,
            args.predict,
            f"model.path={args.model_path}",
            f"indir={indir}",
            f"outdir={outdir}",
            f"device={args.device}",
        ]
        info(" ".join(cmd))
        subprocess.run(cmd, check=True)

        info("Contenu réel de outdir :")
        for p in outdir.rglob("*"):
            print("   ", p)

        result_png = find_best_output_png(outdir)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(result_png, out_path)
        ok(f"Image finale écrite: {out_path}")

    # Vérification
    out_img = cv2.imread(str(out_path))
    diff = int(np.sum(img != out_img))
    info(f"Pixels modifiés: {diff}")
    if diff == 0:
        die("LaMa n’a rien modifié")
    ok("SUCCESS: Inpainting effectif")


if __name__ == "__main__":
    main()
