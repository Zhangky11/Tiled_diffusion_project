import os, gc, torch, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from latent_class import LatentClass
from model import SDLatentTiling

os.environ.setdefault("HF_HOME", "/mydata/cache/huggingface")
torch.cuda.empty_cache(); gc.collect()

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device =", device)

model = SDLatentTiling(scheduler="ddim")
neg = "blured, ugly, deformed, disfigured, poor details, bad anatomy, pixelized, bad order"

lat1 = LatentClass(prompt="Red brick texture", negative_prompt=neg,
                   side_id=[1, 1, None, None], side_dir=["cw", "ccw", None, None])
lat2 = LatentClass(prompt="Green brick texture", negative_prompt=neg,
                   side_id=[1, 1, None, None], side_dir=["cw", "ccw", None, None])

out = model(latents_arr=[lat1, lat2], negative_prompt=neg,
            inference_steps=10, seed=151, cfg_scale=7.5,
            height=512, width=512, max_width=32, max_replica_width=5,
            device=device)

tiled = np.concatenate([out[0].image, out[1].image, out[1].image, out[0].image], axis=1)
plt.imsave("demo_min.png", tiled)
print("saved demo_min.png shape=", tiled.shape)
