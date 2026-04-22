"""
Post-processing seam inpainting for rotation tiling.
Uses the already-cached SD1.5 model to inpaint the seam region.
Manual inpainting: encode image, noise masked region, denoise while
keeping unmasked region locked to original noised latent each step.
"""
import os, gc, torch, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from diffusers import DDIMScheduler, AutoencoderKL, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

os.environ["HF_HOME"] = "/mydata/cache/huggingface"
device = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_ID = "runwayml/stable-diffusion-v1-5"
tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
text_encoder = CLIPTextModel.from_pretrained(MODEL_ID, subfolder="text_encoder").to(device)
unet = UNet2DConditionModel.from_pretrained(MODEL_ID, subfolder="unet").to(device)
vae = AutoencoderKL.from_pretrained(MODEL_ID, subfolder="vae").to(device, dtype=torch.float16)
scheduler = DDIMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")

PAIRS = [
    ("brick",    "Old red brick wall, weathered, photorealistic",
                 "Gray cobblestone stone wall, rough texture, photorealistic"),
    ("forest",   "A dense forest in summer, lush green leaves, sunlight, landscape photo",
                 "A dense forest in autumn, red and orange leaves, sunlight, landscape photo"),
    ("mountain", "A single snow-capped mountain peak, clear blue sky, landscape photo",
                 "Calm flat lake water surface, blue sky, landscape photo"),
]

SEAM_HALF = 64       # mask half-width in pixels (64px each side = 128px total)
SEED = 151
CFG_SCALE = 7.5
STEPS = 30
STRENGTH = 0.8       # img2img strength for inpainting
NEG = "blurry, ugly, seam, visible boundary, artifacts, low quality"

OUT_DIR = "outputs/rotation_seam_inpaint"
os.makedirs(OUT_DIR, exist_ok=True)


def encode_prompt(prompt, negative_prompt):
    tok = tokenizer([prompt, negative_prompt], padding="max_length",
                    max_length=tokenizer.model_max_length, truncation=True,
                    return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        emb = text_encoder(tok)[0]
    return emb  # [2, 77, 768]  (cond, uncond)


def pil_to_latent(img_pil, generator=None):
    img = np.array(img_pil).astype(np.float32) / 255.0
    img = 2.0 * img - 1.0
    img_t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float16)
    with torch.no_grad():
        latent = vae.encode(img_t).latent_dist.sample(generator)
    return latent * vae.config.scaling_factor


def latent_to_pil(latent):
    latent = latent / vae.config.scaling_factor
    with torch.no_grad():
        img = vae.decode(latent).sample
    img = (img / 2 + 0.5).clamp(0, 1)
    img = img[0].cpu().float().permute(1, 2, 0).numpy()
    return Image.fromarray((img * 255).astype(np.uint8))


for name, pa, pb in PAIRS:
    print(f"\n=== {name} ===")

    # Load baseline grid: row1=[A|rotB] 512x1024, row2=[I1|I2] 512x1024
    grid = np.array(Image.open(
        f"outputs/rotation_diffdiff_baseline/{name}_tiled.png").convert("RGB"))
    h = grid.shape[0] // 2
    inp_row = grid[:h]
    tiled_row = grid[h:]

    tile_w = tiled_row.shape[1] // 2  # 512
    seam_x = tile_w

    # Crop 512x512 centered on seam
    crop_left = seam_x - 256
    crop_right = seam_x + 256
    crop_pil = Image.fromarray(tiled_row[:, crop_left:crop_right, :].astype(np.uint8))

    # Latent-space mask: seam region = 1 (inpaint), rest = 0 (keep)
    # Image is 512x512, latent is 64x64. SEAM_HALF=64px = 8 latent pixels each side
    latent_seam_half = SEAM_HALF // 8
    latent_w = 64
    latent_center = latent_w // 2
    mask_latent = torch.zeros(1, 1, 64, 64, device=device, dtype=torch.float32)
    mask_latent[:, :, :, latent_center - latent_seam_half:latent_center + latent_seam_half] = 1.0

    # Encode prompt
    prompt = f"{pa}, {pb}, seamless texture transition, photorealistic"
    text_emb = encode_prompt(prompt, NEG)

    # Encode image
    generator = torch.Generator(device=device).manual_seed(SEED)
    init_latent = pil_to_latent(crop_pil, generator).float()

    # Set up timesteps for img2img (skip early steps)
    scheduler.set_timesteps(STEPS)
    init_timestep = min(int(STEPS * STRENGTH), STEPS)
    t_start = max(STEPS - init_timestep, 0)
    timesteps = scheduler.timesteps[t_start:]

    # Add noise to get starting latent
    noise = torch.randn(init_latent.shape, generator=generator, device=device, dtype=init_latent.dtype)
    start_latent = scheduler.add_noise(init_latent, noise, timesteps[:1])

    # Pre-compute noised originals for each remaining timestep (for mask replacement)
    noised_originals = {}
    for t in timesteps:
        noised_originals[t.item()] = scheduler.add_noise(init_latent, noise, t)

    latent = start_latent.clone()

    for i, t in enumerate(timesteps):
        # Replace unmasked region with original noised latent
        orig_noised = noised_originals[t.item()]
        latent = mask_latent * latent + (1.0 - mask_latent) * orig_noised

        # UNet forward
        latent_input = torch.cat([latent, latent])
        latent_input = scheduler.scale_model_input(latent_input, t)
        with torch.no_grad():
            noise_pred = unet(latent_input, t,
                              encoder_hidden_states=text_emb).sample
        noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + CFG_SCALE * (noise_pred_cond - noise_pred_uncond)
        latent = scheduler.step(noise_pred, t, latent).prev_sample

        print(f"  step {i+1}/{len(timesteps)}", end="\r")

    # Final: replace unmasked with clean original
    latent = mask_latent * latent + (1.0 - mask_latent) * init_latent

    # Decode
    result_pil = latent_to_pil(latent.half())
    result_arr = np.array(result_pil)

    # Paste back
    tiled_fixed = tiled_row.copy()
    tiled_fixed[:, crop_left:crop_right, :] = result_arr

    # Save 3 rows: input | baseline | inpainted
    out_grid = np.concatenate([inp_row, tiled_row, tiled_fixed], axis=0)
    out_path = f"{OUT_DIR}/{name}_tiled.png"
    plt.imsave(out_path, np.clip(out_grid / 255.0, 0, 1))
    print(f"\nsaved {out_path}")
    torch.cuda.empty_cache(); gc.collect()

print("\nDone!")
