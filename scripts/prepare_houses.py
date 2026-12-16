"""Turn one SVHN archive into 64x64 pictures:  python -I scripts/prepare_houses.py train.tar.gz houses-train.npz

Each photo is cropped to its number plus 30%, then resized, the usual way to use SVHN's full numbers.
Reads the archive in memory and never unpacks it. Numbers longer than five digits are left out.
"""
import io
import sys
import tarfile

import h5py
import numpy as np
from PIL import Image

SIZE, MAX_DIGITS = 64, 5


def values(f, dataset):
    """A MATLAB field holds one number directly, or references to several."""
    if dataset.dtype.kind == "O":
        return [float(f[r][0, 0]) for r in dataset[:, 0]]
    return [float(dataset[0, 0])]


def labels(data):
    """{file name: (digits, (left, top, right, bottom))}"""
    out = {}
    with h5py.File(io.BytesIO(data), "r") as f:
        for name, box in zip(f["digitStruct/name"][:, 0], f["digitStruct/bbox"][:, 0]):
            g = f[box]
            v = {k: np.array(values(f, g[k])) for k in ("label", "left", "top", "width", "height")}
            edges = (v["left"].min(), v["top"].min(), (v["left"] + v["width"]).max(), (v["top"] + v["height"]).max())
            out["".join(chr(int(c)) for c in f[name][:, 0])] = [int(d) % 10 for d in v["label"]], edges
    return out


def crop(img, edges):
    left, top, right, bottom = edges
    dx, dy = 0.15 * (right - left), 0.15 * (bottom - top)
    box = (max(0, round(left - dx)), max(0, round(top - dy)),
           min(img.width, round(right + dx)), min(img.height, round(bottom + dy)))
    return np.asarray(img.convert("RGB").crop(box).resize((SIZE, SIZE), Image.Resampling.BILINEAR))


def main(archive, out):
    with tarfile.open(archive, "r:gz") as t:
        mat = next(m for m in t if m.name.endswith("digitStruct.mat"))
        truth = labels(t.extractfile(mat).read())
    images, digits, skipped = [], [], 0
    with tarfile.open(archive, "r:gz") as t:
        for m in t:
            if not m.name.endswith(".png"):
                continue
            number, edges = truth[m.name.rsplit("/", 1)[-1]]
            if len(number) > MAX_DIGITS:
                skipped += 1
                continue
            images.append(crop(Image.open(io.BytesIO(t.extractfile(m).read())), edges))
            digits.append(number + [-1] * (MAX_DIGITS - len(number)))
    np.savez(out, images=np.stack(images), digits=np.array(digits))
    print(f"{out}: {len(images)} photos, {skipped} left out for having more than {MAX_DIGITS} digits")


if __name__ == "__main__":
    main(*sys.argv[1:])
