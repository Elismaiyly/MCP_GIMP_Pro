#!/usr/bin/env python3
import subprocess
import tempfile
import shutil
import os
import sys
from pathlib import Path
import cv2
import numpy as np

# --------------------------------------------------
# CONFIGURATION À ADAPTER SI BESOIN
# --------------------------------------------------
PROJECT_ROOT = Path("/home/el-ismaiyly/gimp-mcp")
LAMA_ROOT    = PROJECT_ROOT / "lama" / "lama"
PREDICT_PY   = LAMA_ROOT / "bin" / "predict.py"
MODEL_DIR   = PROJECT_ROOT / "lama" / "models" / "big-lama"
PYTHON_BIN  = PROJECT_ROOT / "lama" / "venv" / "bin" / "python"

# --------------------------------------------------
def die(msg):
    print(f"❌ {msg}")
    sys.exit(1)

def info(msg):
    print(f"ℹ️  {msg}")

def ok(msg):
    print(f"✅ {msg}")

# --------------------------------------------------
def main():
    if len(sys.argv) != 4:
        die("Usage: run_lama_inpaint_final.py image.png mask.png output.png")

    image_path = Path(sys.argv[1]).resolve()
    mask_path  = Path(sys.argv[2]).resolve()
    out_path   = Path(sys.argv[3]).resolve()

    if not image_path.exists():
        die(f"Image introuvable: {image_path}")
    if not mask_path.exists():
        die(f"Masque introuvable: {mask_path}")

    # --------------------------------------------------
    # LECTURE IMAGE + MASQUE
    # --------------------------------------------------
    image = cv2.imread(str(image_path))
    if image is None:
        die("Impossible de lire l'image")

    h, w, _ = image.shape

    mask_gray = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask_gray is None:
        die("Impossible de lire le masque")

    if mask_gray.shape != (h, w):
        die("Masque et image n'ont pas la même taille")

    # --------------------------------------------------
    # MASQUE STRICT POUR LAMA
    # 255 = zone À SUPPRIMER
    # 0   = zone À CONSERVER
    # --------------------------------------------------
    _, mask_bin = cv2.threshold(mask_gray, 128, 255, cv2.THRESH_BINARY)

    white_pixels = np.sum(mask_bin == 255)
    info(f"Pixels à inpaint (blancs): {white_pixels}")

    if white_pixels == 0:
        die("Masque vide → rien à inpaint")

    # --------------------------------------------------
    # DOSSIER TEMPORAIRE
    # --------------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        indir = tmp / "indir"
        indir.mkdir()

        img_lama  = indir / "img.png"
        mask_lama = indir / "img_mask001.png"

        cv2.imwrite(str(img_lama), image)
        cv2.imwrite(str(mask_lama), mask_bin)

        # --------------------------------------------------
        # ENVIRONNEMENT LAMA
        # --------------------------------------------------
        env = os.environ.copy()
        env["PYTHONPATH"] = str(LAMA_ROOT)

        cmd = [
            str(PYTHON_BIN),
            str(PREDICT_PY),
            f"model.path={MODEL_DIR}",
            f"indir={indir}",
            f"outdir={indir}",
            "device=cpu",
        ]

        info("Lancement LaMa …")
        subprocess.run(
            cmd,
            cwd=str(LAMA_ROOT),
            env=env,
            check=True
        )

        # --------------------------------------------------
        # LAMA A ÉCRASÉ img.png
        # --------------------------------------------------
        if not img_lama.exists():
            die("LaMa n'a pas produit img.png")

        result = cv2.imread(str(img_lama))
        if result is None:
            die("Impossible de lire l'image résultat")

        cv2.imwrite(str(out_path), result)
        ok(f"Image finale écrite : {out_path}")

        # --------------------------------------------------
        # VÉRIFICATION
        # --------------------------------------------------
        diff = np.sum(image != result)
        pct = diff / image.size * 100

        info(f"Pixels modifiés: {diff}")
        info(f"Pourcentage: {pct:.2f}%")

        if diff == 0:
            die("ÉCHEC : image identique")
        else:
            ok("SUCCÈS : LaMa a bien modifié l'image")

# --------------------------------------------------
if __name__ == "__main__":
    main()

