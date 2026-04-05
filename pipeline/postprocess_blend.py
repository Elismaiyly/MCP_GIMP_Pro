#!/usr/bin/env python3
import argparse
import cv2
import numpy as np

def read_rgb(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

def write_rgb(path, rgb):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(path, bgr)
    if not ok:
        raise RuntimeError(f"Cannot write image: {path}")

def read_mask01(path):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise RuntimeError(f"Cannot read mask: {path}")
    return (m.astype(np.float32) / 255.0)

def clamp01(x):
    return np.clip(x, 0.0, 1.0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--lama", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--out",  required=True)
    ap.add_argument("--feather", type=int, default=11)     # 5..25 typiquement
    ap.add_argument("--edge_blur", type=int, default=3)    # 1..5 typiquement
    ap.add_argument("--grain", type=float, default=0.006)  # 0.0..0.02
    ap.add_argument("--ring", type=int, default=25)        # épaisseur zone voisine
    args = ap.parse_args()

    orig = read_rgb(args.orig).astype(np.float32) / 255.0
    lama = read_rgb(args.lama).astype(np.float32) / 255.0
    m0   = read_mask01(args.mask)

    h, w = m0.shape
    if orig.shape[:2] != (h, w) or lama.shape[:2] != (h, w):
        raise RuntimeError("Size mismatch between orig/lama/mask")

    # 1) Feathering du masque
    k = max(1, int(args.feather))
    if k % 2 == 0:
        k += 1
    m = cv2.GaussianBlur(m0, (k, k), 0)
    m = clamp01(m)

    # 2) Blend progressif
    m3 = m[..., None]
    blend = orig * (1.0 - m3) + lama * m3

    # 3) Harmonisation luminance (zone reconstruite vs anneau voisin)
    # anneau = dilatation(mask) - mask
    ring_px = max(3, int(args.ring))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*ring_px+1, 2*ring_px+1))
    dil = cv2.dilate((m0 > 0.5).astype(np.uint8), kernel, iterations=1)
    ring = (dil.astype(bool) & ~(m0 > 0.5))

    rec  = (m0 > 0.5)

    # luminance simple
    def lum(x):
        return 0.2126*x[...,0] + 0.7152*x[...,1] + 0.0722*x[...,2]

    L_blend = lum(blend)
    # sécurités si anneau trop petit
    if np.count_nonzero(rec) > 50 and np.count_nonzero(ring) > 50:
        mean_rec  = float(np.mean(L_blend[rec]))
        mean_ring = float(np.mean(L_blend[ring]))
        # gain doux (évite sur-correction)
        gain = mean_ring / (mean_rec + 1e-6)
        gain = np.clip(gain, 0.85, 1.15)

        # applique gain uniquement dans zone masquée, et adouci par m
        blend = blend * (1.0 + (gain - 1.0) * m3)

    blend = clamp01(blend)

    # 4) Blur local sur la frontière (0.1 < m < 0.9)
    eb = max(1, int(args.edge_blur))
    if eb % 2 == 0:
        eb += 1
    blur = cv2.GaussianBlur(blend, (eb, eb), 0)

    edge = (m > 0.08) & (m < 0.92)
    edge3 = edge[..., None].astype(np.float32)
    blend = blend*(1.0-edge3) + blur*edge3

    # 5) Grain léger uniquement dans la zone reconstruite
    g = float(args.grain)
    if g > 0:
        noise = np.random.normal(0.0, g, size=blend.shape).astype(np.float32)
        blend = clamp01(blend + noise * m3)

    out = (blend * 255.0).round().astype(np.uint8)
    write_rgb(args.out, out)

if __name__ == "__main__":
    main()




