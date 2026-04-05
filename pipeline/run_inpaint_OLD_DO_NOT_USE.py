#!/usr/bin/env python3
import argparse
from pathlib import Path
import subprocess
import sys
import shutil
import tempfile
import os
import time

from PIL import Image, ImageOps


def main():
    parser = argparse.ArgumentParser("LaMa inpainting runner (FINAL FIX)")
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    image = Path(args.image).expanduser().resolve()
    mask  = Path(args.mask).expanduser().resolve()
    out   = Path(args.out).expanduser().resolve()

    if not image.exists():
        sys.exit(f"❌ image not found: {image}")
    if not mask.exists():
        sys.exit(f"❌ mask not found: {mask}")

    # Racine projet gimp-mcp
    root = Path(__file__).resolve().parents[1]

    lama_root     = root / "lama"
    lama_pkg_root = lama_root / "lama"
    predict_py    = lama_pkg_root / "bin" / "predict.py"
    model_dir     = lama_root / "models" / "big-lama"
    venv_python   = lama_root / "venv" / "bin" / "python"

    if not predict_py.exists():
        sys.exit(f"❌ predict.py missing: {predict_py}")
    if not (model_dir / "config.yaml").exists():
        sys.exit(f"❌ model config missing in {model_dir}")
    if not venv_python.exists():
        sys.exit(f"❌ LaMa venv python missing")

    with tempfile.TemporaryDirectory() as job_dir:
        job_dir = Path(job_dir)
        indir = job_dir / "indir"
        indir.mkdir(parents=True, exist_ok=True)

        # ---------------- IMAGE ----------------
        shutil.copy(image, indir / "img.png")

        # ---------------- MASK -----------------
        m = Image.open(mask).convert("L")
        m = ImageOps.invert(m)  # LaMa: NOIR = inpaint
        m.save(indir / "img_mask001.png")

        # ---------------- ENV ------------------
        env = os.environ.copy()
        env["PYTHONPATH"] = str(lama_pkg_root)

        cmd = [
            str(venv_python),
            str(predict_py),
            f"model.path={model_dir}",
            f"indir={indir}",
            f"outdir={indir}",
            f"device={args.device}",
        ]

        print("▶ Commande LaMa :")
        print(" ".join(cmd))

        t0 = time.time()
        subprocess.run(cmd, check=True, env=env, cwd=str(lama_pkg_root))
        print(f"✅ LaMa terminé en {time.time() - t0:.2f}s")

        # ---------------- SORTIE ----------------
        result = indir / "img.png"

        if not result.exists():
            sys.exit("❌ img.png manquant après inférence LaMa")

        shutil.copy(result, out)
        print("✅ Image finale écrite :", out)


if __name__ == "__main__":
    main()
