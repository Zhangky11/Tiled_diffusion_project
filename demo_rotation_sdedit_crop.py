"""Plan B -- 512x512 seam-crop SDEdit with feathered paste-back.

Self-contained: runs DiffDiff baseline and the SDEdit seam-crop refinement in a single
pass, keeping latents in memory (no torch.save/torch.load roundtrip).

Pipeline per pair:
  1. Run DiffDiff on (A, rot90(B)) -- same params as demo_diffdiff_rotation.py.
  2. Take each tile's final post_latent, drop 32-col padding -> (1, 4, 64, 64).
  3. Concat -> composite latent (1, 4, 64, 128) representing 512x1024.
  4. Decode composite once -> diffdiff_row (Row 2).
  5. For each STRENGTH in {0.30, 0.40, 0.50}:
       a. Crop seam region in latent space: x=[32, 96] -> (1, 4, 64, 64).
       b. add_noise + reverse loop + decode -> 512x512 sdedit_crop.
       c. Feather back into diffdiff_row -> Row N.
  6. Save: (a) a 5-row comparison grid, (b) each row as individual PNG.

Output layout:
  outputs/rotation_sdedit_crop/
      {name}_tiled.png                        5-row comparison grid
      individual/
          input/{name}.png                    Row 1 -- [A | rot(B)]
          diffdiff/{name}.png                 Row 2 -- DiffDiff baseline composite
          sdedit_s030/{name}.png              Row 3 -- SDEdit strength=0.30
          sdedit_s040/{name}.png              Row 4 -- SDEdit strength=0.40
          sdedit_s050/{name}.png              Row 5 -- SDEdit strength=0.50
"""

import os, gc, torch, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from latent_class import LatentClass
from model import SDLatentTiling
from latent_handler import LatentHandler
from utils import preprocess, generate_graph_groups

os.environ.setdefault("HF_HOME", "/mydata/cache/huggingface")
torch.cuda.empty_cache(); gc.collect()
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device =", device)

model = SDLatentTiling(scheduler="ddim")
model.vae = model.vae.half()
model.vae.enable_slicing()
model.vae.enable_tiling()
_orig_encode, _orig_decode = model.vae.encode, model.vae.decode
model.vae.encode = lambda x, **kw: _orig_encode(x.to(dtype=torch.float16), **kw)
model.vae.decode = lambda x, **kw: _orig_decode(x.to(dtype=torch.float16), **kw)

NEG = "blurry, ugly, deformed, disfigured, poor details, bad anatomy, pixelized, low quality"

PAIRS = [
    ("brick",         "Old red brick wall, weathered, photorealistic",
                      "Gray cobblestone stone wall, rough texture, photorealistic"),
    ("forest",        "A dense forest in summer, lush green leaves, sunlight, landscape photo",
                      "A dense forest in autumn, red and orange leaves, sunlight, landscape photo"),
    ("mountain",      "A single snow-capped mountain peak, clear blue sky, no water, no lake, landscape photo",
                      "Calm flat lake water surface, only water, no mountain, no reflection, blue sky, landscape photo"),
    ("leaves_pebbles","Top-down photo of ground covered with fallen autumn leaves, red orange yellow leaves, dense leaf cover, only leaves, no stones, no pebbles, photorealistic",
                      "Top-down photo of ground covered with smooth gray river pebbles, densely packed small pebbles, only stones, no leaves, no plants, photorealistic"),
    ("lava_basalt",   "Molten orange glowing lava surface, cracked glowing crust, photorealistic",
                      "Solidified black volcanic basalt rock, rough cooled surface, photorealistic"),
]

# DiffDiff params (fixed per CLAUDE.md)
MAX_WIDTH = 32
MAX_REPLICA_WIDTH = 5
INFERENCE_STEPS = 30
SEED = 151
CFG_SCALE = 7.5
BAND = 16

# SDEdit params
STRENGTH_SWEEP = [0.30, 0.40, 0.50]
CROP_X0_PIX, CROP_X1_PIX = 256, 768
CROP_X0_LAT, CROP_X1_LAT = CROP_X0_PIX // 8, CROP_X1_PIX // 8   # 32, 96
FEATHER_WIDTH = 64

OUT_DIR = "outputs/rotation_sdedit_crop"
INDIV_DIR = f"{OUT_DIR}/individual"
INDIV_SUBS = ["input", "diffdiff", "sdedit_s030", "sdedit_s040", "sdedit_s050"]
os.makedirs(OUT_DIR, exist_ok=True)
for sub in INDIV_SUBS:
    os.makedirs(f"{INDIV_DIR}/{sub}", exist_ok=True)


def make_seam_map(h, w, max_width, band, dev, dtype):
    m = torch.ones((h, w), device=dev, dtype=dtype)
    content_w = w - 2 * max_width
    m[:, :max_width] = 0.0
    m[:, max_width + content_w:] = 0.0
    b = min(band, content_w // 2)
    if b > 0:
        ramp = torch.linspace(0, 1, b, device=dev, dtype=dtype)
        m[:, max_width:max_width + b] = ramp.unsqueeze(0)
        m[:, max_width + content_w - b:max_width + content_w] = ramp.flip(0).unsqueeze(0)
    return m


def encode_prompt_pair(positive, negative):
    t_neg = model.tokenizer([negative], padding="max_length",
                            max_length=model.tokenizer.model_max_length,
                            truncation=True, return_tensors="pt").input_ids.to(device)
    t_pos = model.tokenizer([positive], padding="max_length",
                            max_length=model.tokenizer.model_max_length,
                            truncation=True, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        e_neg = model.text_encoder(t_neg)[0]
        e_pos = model.text_encoder(t_pos)[0]
    return torch.cat([e_neg, e_pos], dim=0)


def decode_latent(lat):
    with torch.no_grad():
        img = model.vae.decode(lat / model.vae.config.scaling_factor).sample
    img = (img / 2 + 0.5).clamp(0, 1)
    return img[0].cpu().float().numpy().transpose(1, 2, 0)


def run_diffdiff(img_a, img_b, pa, pb):
    """Replicates demo_diffdiff_rotation.py for a single pair. Returns (post_latent_I1, post_latent_I2)."""
    lat1 = LatentClass(prompt=pa, negative_prompt=NEG,
                       side_id=[1, 2, None, None],
                       side_dir=["cw", "ccw", None, None],
                       source_image=img_a)
    lat2 = LatentClass(prompt=pb, negative_prompt=NEG,
                       side_id=[2, 1, None, None],
                       side_dir=["cw", "ccw", None, None],
                       source_image=img_b)
    latents_arr = [lat1, lat2]
    for latent in latents_arr:
        latent.set_text_embs(tokenizer=model.tokenizer, text_encoder=model.text_encoder)

    generator = torch.Generator(device='cuda').manual_seed(SEED)
    model.scheduler.set_timesteps(INFERENCE_STEPS)
    timesteps = model.scheduler.timesteps
    total_steps = len(timesteps)

    for latent in latents_arr:
        image = preprocess(latent.source_image).to(device=device, dtype=latent.text_embeddings.dtype)
        init_latents = model.vae.encode(image).latent_dist.sample(generator) * model.vae.config.scaling_factor
        init_latents = init_latents.float()
        noise = torch.randn(init_latents.shape, generator=generator, device=device, dtype=init_latents.dtype)
        stacks = [model.scheduler.add_noise(init_latents, noise, t) for t in timesteps]
        owm = torch.cat(stacks, dim=0)
        B, F, H, W = owm.shape
        rand_x = torch.randn(B, F, H, MAX_WIDTH, generator=generator, device=device, dtype=owm.dtype)
        owm = torch.cat([rand_x, owm, rand_x.clone()], dim=3)
        latent._dd_owm = owm
        latent.pre_latent = owm[:1].clone()
        latent.clone_post_latents()

    _, _, lh, lw = latents_arr[0].pre_latent.shape
    dd_map = make_seam_map(lh, lw, MAX_WIDTH, BAND, device, latents_arr[0].pre_latent.dtype)
    thresholds = torch.arange(total_steps, device=device, dtype=dd_map.dtype) / float(total_steps)
    graph_groups = generate_graph_groups(latents_arr)

    for i, t in enumerate(timesteps):
        mask = (dd_map > thresholds[i]).to(dtype=latents_arr[0].pre_latent.dtype).unsqueeze(0).unsqueeze(0)
        for latent in latents_arr:
            latent.pre_latent = latent._dd_owm[i:i+1] * mask + latent.pre_latent * (1.0 - mask)
        latents_arr = LatentHandler.apply_similarity_constraint(
            latents_arr, i, groups=graph_groups,
            max_width=MAX_WIDTH, max_replica_width=MAX_REPLICA_WIDTH)
        for latent in latents_arr:
            latent.clone_post_latents()
        latents_arr = LatentHandler.tile(latents_arr, i, groups=graph_groups, max_width=MAX_WIDTH)
        for latent in latents_arr:
            torch.cuda.empty_cache(); gc.collect()
            latent_model_input = torch.cat([latent.post_latent] * 2)
            latent_model_input = model.scheduler.scale_model_input(latent_model_input, timestep=t)
            with torch.no_grad():
                noise_pred = model.unet(latent_model_input, t,
                                        encoder_hidden_states=latent.text_embeddings).sample
            noise_uncond, noise_cond = noise_pred.chunk(2)
            noise_pred = noise_uncond + CFG_SCALE * (noise_cond - noise_uncond)
            latent_new = model.scheduler.step(noise_pred, t, latent.post_latent).prev_sample
            latent.pre_latent = latent_new
            latent.clone_post_latents()
        print(f"  diffdiff step {i+1}/{total_steps}", end="\r")
    print()

    latents_arr = LatentHandler.apply_similarity_constraint(
        latents_arr, total_steps, groups=graph_groups,
        max_width=MAX_WIDTH, max_replica_width=MAX_REPLICA_WIDTH)
    for latent in latents_arr:
        latent.clone_post_latents()
    latents_arr = LatentHandler.tile(latents_arr, total_steps, groups=graph_groups, max_width=MAX_WIDTH)
    latents_arr = LatentHandler.apply_random_padding_constraint(
        latents_arr, groups=graph_groups, max_width=MAX_WIDTH)

    return latents_arr[0].post_latent.detach(), latents_arr[1].post_latent.detach()


def sdedit_from_latent(lat0, prompt, strength):
    text_emb = encode_prompt_pair(prompt, NEG)
    generator = torch.Generator(device="cuda").manual_seed(SEED)
    model.scheduler.set_timesteps(INFERENCE_STEPS)
    timesteps = model.scheduler.timesteps
    t_start_count = max(1, round(INFERENCE_STEPS * strength))
    start_idx = INFERENCE_STEPS - t_start_count
    noise = torch.randn(lat0.shape, generator=generator, device=device, dtype=lat0.dtype)
    lat = model.scheduler.add_noise(lat0, noise, timesteps[start_idx])
    for i in range(start_idx, INFERENCE_STEPS):
        t = timesteps[i]
        lat_in = torch.cat([lat] * 2)
        lat_in = model.scheduler.scale_model_input(lat_in, timestep=t)
        with torch.no_grad():
            noise_pred = model.unet(lat_in, t, encoder_hidden_states=text_emb).sample
        noise_uncond, noise_cond = noise_pred.chunk(2)
        noise_pred = noise_uncond + CFG_SCALE * (noise_cond - noise_uncond)
        lat = model.scheduler.step(noise_pred, t, lat).prev_sample
    return np.clip(decode_latent(lat), 0, 1)


def feather_mask(H, W, feather):
    m = np.ones((H, W), dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, feather, dtype=np.float32)
    m[:, :feather] = ramp[None, :]
    m[:, W - feather:] = ramp[::-1][None, :]
    return m[..., None]


def save_img(arr, path):
    plt.imsave(path, np.clip(arr, 0, 1))


for name, pa, pb in PAIRS:
    grid_path = f"{OUT_DIR}/{name}_tiled.png"
    if os.path.exists(grid_path):
        print(f"\n=== {name} === skip (exists)")
        continue
    print(f"\n=== {name} ===")

    img_a = Image.open(f"inputs/{name}_A.png").convert("RGB")
    img_b = Image.open(f"inputs/{name}_B.png").convert("RGB").rotate(90, expand=True)
    input_row = np.concatenate([np.array(img_a) / 255.0, np.array(img_b) / 255.0], axis=1).astype(np.float32)

    # Run DiffDiff end-to-end in memory
    print("  running DiffDiff...")
    lat_i1, lat_i2 = run_diffdiff(img_a, img_b, pa, pb)

    # Drop 32-col padding each side, concat into composite (1, 4, 64, 128) -> 512x1024 image
    lat_i1_c = lat_i1[:, :, :, MAX_WIDTH:-MAX_WIDTH]
    lat_i2_c = lat_i2[:, :, :, MAX_WIDTH:-MAX_WIDTH]
    composite_lat = torch.cat([lat_i1_c, lat_i2_c], dim=3)

    diffdiff_row = np.clip(decode_latent(composite_lat), 0, 1)

    prompt = f"{pa}, {pb}, photorealistic"
    print(f"  prompt: {prompt}")

    rows = [input_row, diffdiff_row]
    per_row = {"input": input_row, "diffdiff": diffdiff_row}
    mask2d = feather_mask(512, CROP_X1_PIX - CROP_X0_PIX, FEATHER_WIDTH)

    for s in STRENGTH_SWEEP:
        print(f"  STRENGTH={s:.2f}")
        crop_lat = composite_lat[:, :, :, CROP_X0_LAT:CROP_X1_LAT].contiguous()
        sdedit_crop = sdedit_from_latent(crop_lat, prompt, s)
        orig_crop = diffdiff_row[:, CROP_X0_PIX:CROP_X1_PIX]
        blended = mask2d * sdedit_crop + (1.0 - mask2d) * orig_crop
        out = diffdiff_row.copy()
        out[:, CROP_X0_PIX:CROP_X1_PIX] = blended
        rows.append(out)
        per_row[f"sdedit_s{int(round(s * 100)):03d}"] = out
        torch.cuda.empty_cache(); gc.collect()

    # Grid
    grid = np.concatenate(rows, axis=0)
    save_img(grid, grid_path)
    print(f"  saved grid {grid_path} shape={grid.shape}")

    # Individual rows
    for sub, img in per_row.items():
        p = f"{INDIV_DIR}/{sub}/{name}.png"
        save_img(img, p)
        print(f"  saved {p}")

    torch.cuda.empty_cache(); gc.collect()

print("\nDone!")
