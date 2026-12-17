"""Export rectified per-mirror patches for a list of frames to one HDF5 file.

Usage:

    python scripts/07_export_mirrors.py <lista.txt | katalog | kadr.jpg> wyniki.h5 [config.yaml] [patch_size]

Pierwszy argument moze byc:
  - plikiem .txt z jedna sciezka do kadru na linie,
  - katalogiem (przeszukiwanym rekurencyjnie w poszukiwaniu *.jpg),
  - pojedynczym kadrem.

Kazdy kadr jest prostowany do 249 kwadratowych lat (domyslnie 17x17 px) przez
cv2.warpPerspective na podstawie rogow poligonu danego lustra (geometry.polygons) -
wiec kazda lata to kanoniczny widok lustra niezaleznie od perspektywy kamery.

Wynik, plik h5 z trzema datasetami:
    image_name: (N,)                         str   - nazwa pliku kadru
    images:     (N, H, W, 3)                 uint8 - oryginalne kadry (BGR)
    mirrors:    (N, 249, patch, patch, 3)     uint8 - wyprostowane laty luster (BGR)
"""
import sys
import os
import glob
import numpy as np
import cv2
import h5py
from magic_mirrors import load_config, geometry


def resolve_paths(arg):
    if os.path.isdir(arg):
        return sorted(glob.glob(os.path.join(arg, "**", "*.jpg"), recursive=True))
    if arg.lower().endswith(".txt"):
        with open(arg) as f:
            return [line.strip() for line in f if line.strip()]
    return [arg]


def mirror_transforms(polys, patch):
    dst = np.array([[0, 0], [patch - 1, 0], [patch - 1, patch - 1], [0, patch - 1]], np.float32)
    return [cv2.getPerspectiveTransform(q.astype(np.float32), dst) for q in polys]


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    src, out_h5 = sys.argv[1], sys.argv[2]
    cfg_path = sys.argv[3] if len(sys.argv) > 3 else "config.yaml"
    patch = int(sys.argv[4]) if len(sys.argv) > 4 else 17

    cfg = load_config(cfg_path)
    H, W = cfg["frame"]["height"], cfg["frame"]["width"]

    paths = resolve_paths(src)
    assert paths, f"brak kadrow w {src}"

    polys = geometry.polygons(cfg["geometry"]["inset"])
    transforms = mirror_transforms(polys, patch)
    M = geometry.N_MIRRORS
    N = len(paths)

    with h5py.File(out_h5, "w") as hf:
        names_ds = hf.create_dataset("image_name", (N,), dtype=h5py.string_dtype())
        images_ds = hf.create_dataset("images", (N, H, W, 3), dtype=np.uint8,
                                       chunks=(1, H, W, 3), compression="gzip")
        mirrors_ds = hf.create_dataset("mirrors", (N, M, patch, patch, 3), dtype=np.uint8,
                                        chunks=(1, M, patch, patch, 3), compression="gzip")
        for i, p in enumerate(paths):
            img = cv2.imread(p)
            assert img is not None and img.shape[:2] == (H, W), f"nieprawidlowy kadr: {p}"
            names_ds[i] = os.path.basename(p)
            images_ds[i] = img
            mirrors_ds[i] = np.stack([cv2.warpPerspective(img, T, (patch, patch)) for T in transforms])

    print(f"zapisano {N} kadrow x {M} luster ({patch}x{patch}) -> {out_h5}")


if __name__ == "__main__":
    main()