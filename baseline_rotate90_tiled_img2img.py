import os
import gc

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from latent_class import LatentClass
from model import SDLatentTiling


PAIRS = [
    ("brick", "Old red brick wall, weathered, photorealistic", "Gray cobblestone stone wall, rough texture, photorealistic"),
    ("forest", "A dense forest in summer, lush green leaves, sunlight, landscape photo", "A dense forest in autumn, red and orange leaves, sunlight, landscape photo"),
    ("mountain", "A single snow-capped mountain peak, clear blue sky, no water, no lake, landscape photo", "Calm flat lake water surface, only water, no mountain, no reflection, blue sky, landscape photo"),
]


def main():
    os.environ.setdefault("HF_HOME", "/mydata/cache/huggingface")
    torch.cuda.empty_cache()
    gc.collect()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device =", device)

    model = SDLatentTiling(scheduler="ddim")
    # Keep VAE decode memory low (same trick as demo_img2img_tiling.py)
    model.vae = model.vae.half()
    model.vae.enable_slicing()
    model.vae.enable_tiling()
    _orig_encode, _orig_decode = model.vae.encode, model.vae.decode
    model.vae.encode = lambda x, **kw: _orig_encode(x.to(dtype=torch.float16), **kw)
    model.vae.decode = lambda x, **kw: _orig_decode(x.to(dtype=torch.float16), **kw)

    neg = "blurry, ugly, deformed, disfigured, poor details, bad anatomy, pixelized, low quality"

    out_dir = os.path.join(os.path.dirname(__file__), "outputs", "rotation_baseline")
    os.makedirs(out_dir, exist_ok=True)

    for name, pa, pb in PAIRS:
        print(f"=== {name} ===")
        img_a = Image.open(f"inputs/{name}_A.png").convert("RGB")
        img_b = Image.open(f"inputs/{name}_B.png").convert("RGB")

        # Rotate B by 90° clockwise, then resize back to A's size.
        img_b_rot = img_b.rotate(-90, expand=True).resize(img_a.size, resample=Image.Resampling.LANCZOS)

        lat1 = LatentClass(
            prompt=pa,
            negative_prompt=neg,
            side_id=[1, 2, None, None],
            side_dir=["cw", "ccw", None, None],
            source_image=img_a,
        )
        lat2 = LatentClass(
            prompt=pb,
            negative_prompt=neg,
            side_id=[2, 1, None, None],
            side_dir=["cw", "ccw", None, None],
            source_image=img_b_rot,
        )

        out = model(
            latents_arr=[lat1, lat2],
            negative_prompt=neg,
            inference_steps=30,
            seed=151,
            cfg_scale=7.5,
            height=512,
            width=512,
            max_width=32,
            max_replica_width=5,
            strength=0.92,
            device=device,
        )

        # Row 1: [A | rot90(B)]
        row1 = np.concatenate([np.array(img_a) / 255.0, np.array(img_b_rot) / 255.0], axis=1)
        # Row 2: tiled diffusion result from rotated inputs: [I1 | I2]
        row2 = np.concatenate([out[0].image, out[1].image], axis=1)
        grid = np.concatenate([row1, row2], axis=0)

        out_path = os.path.join(out_dir, f"{name}_rotate90_baseline.png")
        plt.imsave(out_path, np.clip(grid, 0, 1))
        print("saved", out_path)
        torch.cuda.empty_cache()
        gc.collect()


if __name__ == "__main__":
    main()

