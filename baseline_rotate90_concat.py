import os
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PairSpec:
    name: str
    a_path: str
    b_path: str


def _find_pairs(inputs_dir: str) -> list[PairSpec]:
    names = ["brick", "forest", "mountain"]
    pairs: list[PairSpec] = []
    for n in names:
        a = os.path.join(inputs_dir, f"{n}_A.png")
        b = os.path.join(inputs_dir, f"{n}_B.png")
        if os.path.exists(a) and os.path.exists(b):
            pairs.append(PairSpec(name=n, a_path=a, b_path=b))
    if not pairs:
        raise FileNotFoundError(f"No input pairs found under {inputs_dir}. Expected *_A.png and *_B.png.")
    return pairs


def _to_row(img_left: Image.Image, img_right: Image.Image) -> np.ndarray:
    return np.concatenate(
        [
            np.array(img_left).astype(np.float32) / 255.0,
            np.array(img_right).astype(np.float32) / 255.0,
        ],
        axis=1,
    )


def main():
    root = os.path.dirname(__file__)
    inputs_dir = os.path.join(root, "inputs")
    outputs_dir = os.path.join(root, "outputs", "rotation_baseline")
    img2img_dir = os.path.join(root, "outputs", "img2img")
    os.makedirs(outputs_dir, exist_ok=True)

    pairs = _find_pairs(inputs_dir)
    for p in pairs:
        img_a = Image.open(p.a_path).convert("RGB")
        img_b = Image.open(p.b_path).convert("RGB")

        # Rotate B by 90 degrees (clockwise), then resize to match A for concat.
        img_b_rot = img_b.rotate(-90, expand=True).resize(img_a.size, resample=Image.Resampling.LANCZOS)

        # Top row: [A | rot90(B)]
        top = _to_row(img_a, img_b_rot)

        # Bottom row: tiled diffusion img2img result [I1 | I2]
        # We reuse the bottom half of the existing img2img rerun comparison image.
        td_path = os.path.join(img2img_dir, f"{p.name}_tiled_rerun.png")
        if not os.path.exists(td_path):
            td_path = os.path.join(root, "outputs", f"{p.name}_tiled.png")
        td_img = Image.open(td_path).convert("RGB")
        w, h = td_img.size
        bottom_half = td_img.crop((0, h // 2, w, h))
        bottom_half = bottom_half.resize((img_a.size[0] * 2, img_a.size[1]), resample=Image.Resampling.LANCZOS)
        bottom = np.array(bottom_half).astype(np.float32) / 255.0

        grid = np.concatenate([top, bottom], axis=0)

        out_path = os.path.join(outputs_dir, f"{p.name}_rotate90_baseline.png")
        Image.fromarray((np.clip(grid, 0, 1) * 255).astype(np.uint8)).save(out_path)
        print("saved", out_path)


if __name__ == "__main__":
    main()

