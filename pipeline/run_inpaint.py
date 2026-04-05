#!/usr/bin/env python3
import sys
import subprocess
import tempfile
import shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

def die(msg):
    print(f"❌ {msg}")
    sys.exit(1)

def info(msg):
    print(f"ℹ️  {msg}")

def ok(msg):
    print(f"✅ {msg}")

def main():
    if len(sys.argv) != 4:
        die("Usage: run_lama_inpaint_final.py IMAGE MASK OUTPUT")

    image_path = Path(sys.argv[1]).resolve()
    mask_path  = Path(sys.argv[2]).resolve()
    out_path   = Path(sys.argv[3]).resolve()

    if not image_path.exists():
        die(f"Image introuvable: {image_path}")
    if not mask_path.exists():
        die(f"Masque introuvable: {mask_path}")

    root = Path(__file__).resolve().parents[1]
    lama_root = root / "lama" / "lama"
    model_dir = root / "lama" / "models" / "big-lama"
    predict_py = lama_root / "bin" / "predict.py"
    venv_python = root / "lama" / "venv" / "bin" / "python"

    if not predict_py.exists():
        die("predict.py introuvable")
    if not (model_dir / "config.yaml").exists():
        die("config.yaml manquant")
    if not venv_python.exists():
        die("python du venv LaMa introuvable")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        indir = tmp / "indir"
        indir.mkdir()

        # Image
        shutil.copy(image_path, indir / "img.png")

        # --------------------------------------------------
        # MASQUE — CORRECTION CRITIQUE
        # --------------------------------------------------
        # Entrée utilisateur : blanc = supprimer
        # LaMa attend        : noir  = supprimer
        mask = Image.open(mask_path).convert("L")
        mask = ImageOps.invert(mask)  # 🔥 LIGNE CLÉ 🔥
        mask.save(indir / "img_mask001.png")

        # Analyse
        arr = np.array(mask)
        info(f"Masque LaMa → noirs (inpaint): {np.sum(arr == 0)}")
        info(f"Masque LaMa → blancs (keep)  : {np.sum(arr == 255)}")

        env = dict(**dict(os.environ))
        env["PYTHONPATH"] = str(lama_root)

        cmd = [
            str(venv_python),
            str(predict_py),
            f"model.path={model_dir}",
            f"indir={indir}",
            f"outdir={indir}",
            "device=cpu"
        ]

        info("Lancement LaMa…")
        subprocess.run(cmd, check=True, cwd=str(lama_root), env=env)

        result = indir / "img.png"
        if not result.exists():
            die("Résultat LaMa introuvable")

        shutil.copy(result, out_path)
        ok(f"Image finale écrite : {out_path}")

        # Vérification
        orig = np.array(Image.open(image_path))
        out  = np.array(Image.open(out_path))
        diff = np.sum(orig != out)

        info(f"Pixels modifiés: {diff}")
        info(f"Pourcentage: {diff / orig.size * 100:.2f}%")

        if diff == 0:
            die("ÉCHEC : image identique")
        else:
            ok("SUCCÈS : LaMa a réellement inpainté")

if __name__ == "__main__":
    import os
    main()
