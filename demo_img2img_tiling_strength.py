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

    strength = float(os.environ.get("TD_STRENGTH", "0.6"))
    steps = int(os.environ.get("TD_STEPS", "30"))
    seed = int(os.environ.get("TD_SEED", "151"))

    model = SDLatentTiling(scheduler="ddim")
    model.vae = model.vae.half()
    model.vae.enable_slicing()
    model.vae.enable_tiling()
    _orig_encode, _orig_decode = model.vae.encode, model.vae.decode
    model.vae.encode = lambda x, **kw: _orig_encode(x.to(dtype=torch.float16), **kw)
    model.vae.decode = lambda x, **kw: _orig_decode(x.to(dtype=torch.float16), **kw)

    neg = "blurry, ugly, deformed, disfigured, poor details, bad anatomy, pixelized, low quality"

    out_dir = os.path.join(os.path.dirname(__file__), "outputs", "img2img")
    os.makedirs(out_dir, exist_ok=True)

    tag = f"s{strength:.2f}".replace(".", "p")
    for name, pa, pb in PAIRS:
        print(f"=== {name} (strength={strength}, steps={steps}) ===")
        img_a = Image.open(f"inputs/{name}_A.png").convert("RGB")
        img_b = Image.open(f"inputs/{name}_B.png").convert("RGB")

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
            source_image=img_b,
        )

        out = model(
            latents_arr=[lat1, lat2],
            negative_prompt=neg,
            inference_steps=steps,
            seed=seed,
            cfg_scale=7.5,
            height=512,
            width=512,
            max_width=32,
            max_replica_width=5,
            strength=strength,
            device=device,
        )

        inp_row = np.concatenate([np.array(img_a) / 255.0, np.array(img_b) / 255.0], axis=1)
        tiled_row = np.concatenate([out[0].image, out[1].image], axis=1)
        grid = np.concatenate([inp_row, tiled_row], axis=0)

        out_path = os.path.join(out_dir, f"{name}_tiled_{tag}.png")
        plt.imsave(out_path, np.clip(grid, 0, 1))
        print("saved", out_path)
        torch.cuda.empty_cache()
        gc.collect()


if __name__ == "__main__":
    main()

