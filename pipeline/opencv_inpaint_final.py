#!/usr/bin/env python3
import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np


def die(msg):
    raise SystemExit(f"❌ {msg}")

def info(msg):
    print(f"ℹ️  {msg}")

def ok(msg):
    print(f"✅ {msg}")

def ensure_binary_mask(mask_gray: np.ndarray) -> np.ndarray:
    # Strict 0/255
    _, mask_bin = cv2.threshold(mask_gray, 127, 255, cv2.THRESH_BINARY)

    white = int(np.sum(mask_bin == 255))
    black = int(np.sum(mask_bin == 0))
    info(f"Masque binaire: blancs={white} noirs={black}")

    if white == 0:
        info("Masque sans zone blanche -> inversion automatique")
        mask_bin = 255 - mask_bin
        white = int(np.sum(mask_bin == 255))
        black = int(np.sum(mask_bin == 0))
        info(f"Après inversion: blancs={white} noirs={black}")

    if white == 0:
        die("Masque vide (aucune zone à inpaint).")
    return mask_bin

def find_best_output_png(outdir: Path) -> Path:
    # LaMa peut écrire dans outdir des fichiers comme img.png, img_mask001.png, ou d'autres noms.
    pngs = sorted(outdir.rglob("*.png"))
    # On élimine les masks évidents
    candidates = [p for p in pngs if "mask" not in p.name.lower()]
    if not candidates:
        # fallback: au moins un png existe
        if pngs:
            return pngs[0]
        die(f"Aucun PNG trouvé dans outdir: {outdir}")
    # Heuristique: prendre le plus gros fichier (souvent le résultat)
    candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
    return candidates[0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feather_strength", type=int, default=25,
                    help="Force du feathering (transition douce du masque)")
    ap.add_argument("--soften_sigma", type=float, default=2.0,
                    help="Sigma du flou local sur zone reconstruite")
    ap.add_argument("--noise_base", type=float, default=4.0,
                    help="Intensité base du bruit (grain) dans la zone reconstruite")
    ap.add_argument("--noise_strength", type=float, default=1.0,
                    help="Force du bruit dépendant de la luminosité (0=off)")


    ap.add_argument("--image", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--out", required=True)

    # Adapte ces chemins à TON installation LaMa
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

    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        die("cv2.imread(image) a échoué.")
    h, w = img.shape[:2]
    info(f"Image: {w}x{h}")

    mask_gray = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask_gray is None:
        die("cv2.imread(mask) a échoué.")

    if mask_gray.shape != (h, w):
        info("Redimensionnement du masque à la taille de l'image")
        mask_gray = cv2.resize(mask_gray, (w, h), interpolation=cv2.INTER_NEAREST)

    mask_bin = ensure_binary_mask(mask_gray)
    # 🔥 AGRANDISSEMENT DU MASQUE (CLÉ DU SUCCÈS)
    expand_px = 60  # ← ajuste: 30 / 40 / 50 / 60 selon besoin

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (expand_px, expand_px)
    )

    mask_bin = cv2.dilate(mask_bin, kernel)

    info(f"Masque agrandi de {expand_px}px")


    # IMPORTANT: LaMa attend généralement un masque 0/255 (blanc = zone à inpaint)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        indir = tmp / "indir"
        outdir = tmp / "outdir"
        indir.mkdir(parents=True, exist_ok=True)
        outdir.mkdir(parents=True, exist_ok=True)

        # Noms attendus par LaMa datasets
        img_in  = indir / "img.png"
        m_in    = indir / "img_mask001.png"

        cv2.imwrite(str(img_in), img)
        cv2.imwrite(str(m_in), mask_bin)

        info("▶ Lancement LaMa…")
        env = os.environ.copy()
        env["PYTHONPATH"] = "/home/el-ismaiyly/gimp-mcp/lama/lama"
        cmd = [
        args.lama_python,
        str(Path(args.predict)),
        f"model.path={args.model_path}",
        f"indir={str(indir)}",
        f"outdir={str(outdir)}",
        f"device={args.device}",
    ]

        info(" ".join(cmd))
        subprocess.run(cmd, check=True, env=env)

        # Récupérer le bon fichier de sortie
        result_png = find_best_output_png(outdir)
        ok(f"Résultat LaMa détecté: {result_png}")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(result_png, out_path)
        ok(f"Image finale écrite: {out_path}")

    # Vérification de différence uniquement dans la zone masquée
        # =========================
    # Lecture résultat LaMa
    # =========================
    out_img = cv2.imread(str(out_path), cv2.IMREAD_COLOR)
    if out_img is None:
        die("Impossible de relire l'image de sortie.")

    # =========================
    # PHASE POST-TRAITEMENT
    # =========================
    info("▶ Post-traitement : feathering + adoucissement local")

    # 1) Masque float 0..1
    mask_float = mask_bin.astype(np.float32) / 255.0

    k = args.feather_strength
    if k % 2 == 0:
        k += 1

    mask_feather = cv2.GaussianBlur(mask_float, (k, k), 0)
    mask_feather = np.clip(mask_feather, 0.0, 1.0)
    # ===== DEBUG VISUEL DU FEATHER (TEMPORAIRE) =====
    cv2.imwrite(
        "/tmp/debug_mask_feather.png",
        (mask_feather * 255).astype(np.uint8)
    )

    # 2) Fusion progressive original / LaMa
    img_f = img.astype(np.float32)
    out_f = out_img.astype(np.float32)

    mask_3 = mask_feather[:, :, None]

    blended = img_f * (1.0 - mask_3) + out_f * mask_3

    # 3) Flou local
    if args.soften_sigma > 0.0:
        blur = cv2.GaussianBlur(
            blended,
            (0, 0),
            sigmaX=args.soften_sigma,
            sigmaY=args.soften_sigma
        )
        blended = blended * (1.0 - mask_3) + blur * mask_3

    final_img = np.clip(blended, 0, 255).astype(np.uint8)
        # =========================
    # =========================
    # POST-POST TRAITEMENT : BRUIT DÉPENDANT DE LA LUMINOSITÉ (PRO)
    # =========================
    info("▶ Ajout de bruit dépendant de la luminosité (zone reconstruite)")

    # Base (réglage global)
    noise_base = float(getattr(args, "noise_base", 4.0))          # 2..6 typique
    noise_strength = float(getattr(args, "noise_strength", 1.0))  # 0..1.5 typique

    # Travail en float
    final_f = final_img.astype(np.float32)

    # 1) Calcul de la luminance (0..1) sur l'image finale (après feather/blur)
    gray = cv2.cvtColor(final_img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gray = np.clip(gray, 0.0, 1.0)

    # 2) Carte d'amplitude: plus sombre => plus de bruit
    # amplitude = noise_base * (0.35 + 0.65*(1-gray)) donne une distribution réaliste
    amp = noise_base * (0.35 + 0.65 * (1.0 - gray)) * noise_strength
    amp = np.clip(amp, 0.0, 15.0)  # sécurité

    # 3) Bruit gaussien (par pixel, 3 canaux)
    noise = np.random.normal(loc=0.0, scale=1.0, size=final_f.shape).astype(np.float32)

    # 4) Application UNIQUEMENT sur zone reconstruite (mask_3 est float 0..1)
    # amp est HxW, on l'étend en HxWx1 pour BGR
    amp3 = amp[:, :, None]
    final_f = final_f + noise * amp3 * mask_3

    # Clamp et retour uint8
    final_img = np.clip(final_f, 0, 255).astype(np.uint8)



    cv2.imwrite(str(out_path), final_img)
    ok("Post-traitement appliqué avec succès")


    # =========================
    # Vérification finale
    # =========================
    mask3 = (mask_bin == 255)
    diff_inside = int(np.sum(img[mask3] != final_img[mask3]))
    total_inside = int(img[mask3].size)

    info(f"Diff dans zone masquée: {diff_inside} / {total_inside} "
         f"({(diff_inside/total_inside*100 if total_inside else 0):.2f}%)")

    if diff_inside == 0:
        die("ÉCHEC: LaMa n'a rien changé dans la zone masquée.")

    ok("SUCCESS: pipeline complet validé")



   


if __name__ == "__main__":
    main()
