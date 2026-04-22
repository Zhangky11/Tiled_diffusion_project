import os, torch
from diffusers import StableDiffusionPipeline

os.environ.setdefault("HF_HOME", "/mydata/cache/huggingface")
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device =", device)

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    safety_checker=None,
).to(device)
pipe.set_progress_bar_config(disable=True)

neg = "blurry, ugly, deformed, disfigured, poor details, bad anatomy, pixelized, low quality"
PAIRS = [
    ("brick",    "Old red brick wall, weathered, photorealistic",
                 "Gray cobblestone stone wall, rough texture, photorealistic"),
    ("forest",   "A dense forest in summer, lush green leaves, sunlight, landscape photo",
                 "A dense forest in autumn, red and orange leaves, sunlight, landscape photo"),
    ("mountain", "A single snow-capped mountain peak, clear blue sky, no water, no lake, landscape photo",
                 "Calm flat lake water surface, only water, no mountain, no reflection, blue sky, landscape photo"),
]

os.makedirs("inputs", exist_ok=True)
for name, pa, pb in PAIRS:
    g = torch.Generator(device=device).manual_seed(151)
    ia = pipe(pa, negative_prompt=neg, num_inference_steps=30,
              guidance_scale=7.5, height=512, width=512, generator=g).images[0]
    g = torch.Generator(device=device).manual_seed(151)
    ib = pipe(pb, negative_prompt=neg, num_inference_steps=30,
              guidance_scale=7.5, height=512, width=512, generator=g).images[0]
    ia.save(f"inputs/{name}_A.png")
    ib.save(f"inputs/{name}_B.png")
    print(f"saved pair {name}")
