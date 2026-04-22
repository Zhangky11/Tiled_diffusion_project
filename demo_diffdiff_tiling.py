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

neg = "blurry, ugly, deformed, disfigured, poor details, bad anatomy, pixelized, low quality"

# Same prompts as gen_inputs.py
PAIRS = [
    ("brick",    "Old red brick wall, weathered, photorealistic",
                 "Gray cobblestone stone wall, rough texture, photorealistic"),
    ("forest",   "A dense forest in summer, lush green leaves, sunlight, landscape photo",
                 "A dense forest in autumn, red and orange leaves, sunlight, landscape photo"),
    ("mountain", "A single snow-capped mountain peak, clear blue sky, no water, no lake, landscape photo",
                 "Calm flat lake water surface, only water, no mountain, no reflection, blue sky, landscape photo"),
]

MAX_WIDTH = 32
MAX_REPLICA_WIDTH = 5
INFERENCE_STEPS = 30
SEED = 151
CFG_SCALE = 7.5
BAND = 16  # content-edge latent pixels open for DiffDiff editing


def make_seam_map(h, w, max_width, band, device, dtype):
    """DiffDiff map for X-axis periodic tiling.
    Both content edges: low (editable). Center: high (locked). Padding: low (free, overwritten by TC)."""
    m = torch.ones((h, w), device=device, dtype=dtype)
    content_w = w - 2 * max_width
    # Padding zones: fully free
    m[:, :max_width] = 0.0
    m[:, max_width + content_w:] = 0.0
    # Content edges: 0->1 ramp over 'band' pixels from each side
    b = min(band, content_w // 2)
    if b > 0:
        ramp = torch.linspace(0, 1, b, device=device, dtype=dtype)
        m[:, max_width:max_width + b] = ramp.unsqueeze(0)
        m[:, max_width + content_w - b:max_width + content_w] = ramp.flip(0).unsqueeze(0)
    return m


os.makedirs("outputs/diffdiff", exist_ok=True)
for name, pa, pb in PAIRS:
    print(f"\n=== {name} ===")
    img_a = Image.open(f"inputs/{name}_A.png").convert("RGB")
    img_b = Image.open(f"inputs/{name}_B.png").convert("RGB")

    lat1 = LatentClass(prompt=pa, negative_prompt=neg,
                       side_id=[1, 2, None, None],
                       side_dir=["cw", "ccw", None, None],
                       source_image=img_a)
    lat2 = LatentClass(prompt=pb, negative_prompt=neg,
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

    # Encode each image and pre-compute original_with_noise at every timestep
    for latent in latents_arr:
        image = preprocess(latent.source_image).to(device=device, dtype=latent.text_embeddings.dtype)
        init_latents = model.vae.encode(image).latent_dist.sample(generator) * model.vae.config.scaling_factor
        init_latents = init_latents.float()
        noise = torch.randn(init_latents.shape, generator=generator, device=device, dtype=init_latents.dtype)

        # Stack noised originals for each timestep: [T, 4, H, W]
        stacks = [model.scheduler.add_noise(init_latents, noise, t) for t in timesteps]
        owm = torch.cat(stacks, dim=0)

        # Add X-axis random padding (same as model.py img2img path)
        B, F, H, W = owm.shape
        rand_x = torch.randn(B, F, H, MAX_WIDTH, generator=generator, device=device, dtype=owm.dtype)
        owm = torch.cat([rand_x, owm, rand_x.clone()], dim=3)
        latent._dd_owm = owm

        # Init from first (most noised) timestep
        latent.pre_latent = owm[:1].clone()
        latent.clone_post_latents()

    # DiffDiff map (same for both tiles: both edges open, center locked)
    _, _, lh, lw = latents_arr[0].pre_latent.shape
    dd_map = make_seam_map(lh, lw, MAX_WIDTH, BAND, device, latents_arr[0].pre_latent.dtype)
    thresholds = torch.arange(total_steps, device=device, dtype=dd_map.dtype) / float(total_steps)

    graph_groups = generate_graph_groups(latents_arr)

    # === Denoising loop ===
    for i, t in enumerate(timesteps):
        # 1) DiffDiff: force center pixels toward noised original on pre_latent
        mask = (dd_map > thresholds[i]).to(dtype=latents_arr[0].pre_latent.dtype).unsqueeze(0).unsqueeze(0)
        for latent in latents_arr:
            latent.pre_latent = latent._dd_owm[i:i+1] * mask + latent.pre_latent * (1.0 - mask)

        # 2) Similarity Constraint (reads/writes pre_latent content edges)
        latents_arr = LatentHandler.apply_similarity_constraint(
            latents_arr, i, groups=graph_groups,
            max_width=MAX_WIDTH, max_replica_width=MAX_REPLICA_WIDTH)

        # 3) Clone pre -> post
        for latent in latents_arr:
            latent.clone_post_latents()

        # 4) Tiling Constraint (reads pre_latent of neighbor, writes post_latent padding)
        latents_arr = LatentHandler.tile(latents_arr, i, groups=graph_groups, max_width=MAX_WIDTH)

        # 5) UNet + scheduler step
        for latent in latents_arr:
            torch.cuda.empty_cache(); gc.collect()
            latent_model_input = torch.cat([latent.post_latent] * 2)
            latent_model_input = model.scheduler.scale_model_input(latent_model_input, timestep=t)
            with torch.no_grad():
                noise_pred = model.unet(latent_model_input, t,
                                        encoder_hidden_states=latent.text_embeddings).sample
            noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + CFG_SCALE * (noise_pred_cond - noise_pred_uncond)
            latent_new = model.scheduler.step(noise_pred, t, latent.post_latent).prev_sample
            latent.pre_latent = latent_new
            latent.clone_post_latents()

        print(f"  step {i+1}/{total_steps}", end="\r")

    # === Post-loop (same as model.py): final SC + TC + Random Padding ===
    latents_arr = LatentHandler.apply_similarity_constraint(
        latents_arr, total_steps, groups=graph_groups,
        max_width=MAX_WIDTH, max_replica_width=MAX_REPLICA_WIDTH)
    for latent in latents_arr:
        latent.clone_post_latents()
    latents_arr = LatentHandler.tile(latents_arr, total_steps, groups=graph_groups, max_width=MAX_WIDTH)
    latents_arr = LatentHandler.apply_random_padding_constraint(
        latents_arr, groups=graph_groups, max_width=MAX_WIDTH)

    # === Decode and crop padding ===
    for latent in latents_arr:
        torch.cuda.empty_cache(); gc.collect()
        lat = latent.post_latent / model.vae.config.scaling_factor
        with torch.no_grad():
            images = model.vae.decode(lat).sample
        images = (images / 2 + 0.5).clamp(0, 1)
        img_t = images[0].cpu().detach().numpy()
        img_rgb = np.transpose(img_t, (1, 2, 0))
        img_rgb = img_rgb[:, MAX_WIDTH * 8:-MAX_WIDTH * 8, :]
        latent.image = img_rgb

    # Visualization: row1 = input [A|B], row2 = tiled [I1|I2]
    inp_row = np.concatenate([np.array(img_a) / 255., np.array(img_b) / 255.], axis=1)
    tiled_row = np.concatenate([latents_arr[0].image, latents_arr[1].image], axis=1)
    grid = np.concatenate([inp_row, tiled_row], axis=0)
    plt.imsave(f"outputs/diffdiff/{name}_tiled.png", np.clip(grid, 0, 1))
    print(f"\nsaved outputs/diffdiff/{name}_tiled.png")
    torch.cuda.empty_cache(); gc.collect()

print("\nDone!")
