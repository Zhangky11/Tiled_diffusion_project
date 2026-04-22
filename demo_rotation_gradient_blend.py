"""
Rotation + DiffDiff tiling with gradient blending at SC/TC seams.
Based on demo_diffdiff_rotation.py (baseline), but replaces hard-copy
in SC and TC with a linear ramp blend to soften direction transitions.
"""
import os, gc, random, torch, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from latent_class import LatentClass
from model import SDLatentTiling
from config import SIMILARITY_ROTATION_MATRIX, TILING_ROTATION_MATRIX
from utils import preprocess, generate_graph_groups, get_tensor_slice_from_latent_and_side_idx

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
BAND = 16
BLEND_MIN = 0.3  # inner-edge blend weight (0=fully existing, 1=fully source, 0.3=recommended)


# ---------------------------------------------------------------------------
# Blending helpers
# ---------------------------------------------------------------------------

def _make_blend_mask(side_idx, width, device, dtype):
    """Create a 1D ramp from 1.0 (boundary side) to BLEND_MIN (inner side),
    shaped for broadcasting onto [B, C, H, W] tensors."""
    if side_idx in (0, 3):  # Right / Down: boundary at high index
        ramp = torch.linspace(BLEND_MIN, 1.0, width, device=device, dtype=dtype)
    else:  # Left / Up: boundary at low index
        ramp = torch.linspace(1.0, BLEND_MIN, width, device=device, dtype=dtype)
    if side_idx in (0, 1):  # horizontal sides -> ramp along W
        return ramp.view(1, 1, 1, width)
    else:  # vertical sides -> ramp along H
        return ramp.view(1, 1, width, 1)


def _write_blended(latent_tensor, rotated, side_idx, offset, width, B, F, H, W):
    """Write rotated strip into latent_tensor with gradient blending."""
    if side_idx == 0:  # Right
        sl = (slice(None), slice(None), slice(None), slice(W - offset - width, W - offset))
    elif side_idx == 1:  # Left
        sl = (slice(None), slice(None), slice(None), slice(offset, offset + width))
    elif side_idx == 2:  # Up
        sl = (slice(None), slice(None), slice(offset, offset + width), slice(None))
    else:  # Down
        sl = (slice(None), slice(None), slice(H - offset - width, H - offset), slice(None))

    existing = latent_tensor[sl].clone()
    mask = _make_blend_mask(side_idx, width, rotated.device, rotated.dtype)
    latent_tensor[sl] = mask * rotated + (1.0 - mask) * existing


# ---------------------------------------------------------------------------
# Blended SC / TC / Random-Padding  (mirrors latent_handler.py logic)
# ---------------------------------------------------------------------------

def apply_similarity_constraint_blended(latents_arr, step, groups,
                                        max_width=10, max_replica_width=5):
    for key, val in groups.items():
        target_latent_idx = val['target_latent_idx']
        target_side_idx = val['target_side_idx']
        len_target = len(target_latent_idx)
        if len_target <= 1:
            continue
        candidate_idx = step % len_target
        source_latent_idx = target_latent_idx[candidate_idx]
        source_side_idx = target_side_idx[candidate_idx]
        latent = latents_arr[source_latent_idx]
        tensor_slice = get_tensor_slice_from_latent_and_side_idx(
            latent=latent.pre_latent, side_idx=source_side_idx,
            max_width=max_width, max_replica_width=max_replica_width)
        for lat_idx, side_idx in zip(target_latent_idx, target_side_idx):
            if source_latent_idx == lat_idx and source_side_idx == side_idx:
                continue
            rotation_value = SIMILARITY_ROTATION_MATRIX[source_side_idx][side_idx]
            rotated_tensor_slice = torch.rot90(tensor_slice, rotation_value, [2, 3])
            current_latent = latents_arr[lat_idx]
            B, F, H, W = latent.pre_latent.size()
            _write_blended(current_latent.pre_latent, rotated_tensor_slice,
                           side_idx, max_width, max_replica_width, B, F, H, W)
    return latents_arr


def tile_blended(latents_arr, step, groups, max_width=10):
    for key, val in groups.items():
        target_latent_idx = val['target_latent_idx']
        target_side_idx = val['target_side_idx']
        len_target = len(target_latent_idx)
        latent_source_id, side_source_id = map(int, key.split('_'))
        candidate_idx = step % len_target
        chosen_latent_idx = target_latent_idx[candidate_idx]
        chosen_side_idx = target_side_idx[candidate_idx]
        source_latent = latents_arr[latent_source_id]
        target_latent = latents_arr[chosen_latent_idx]
        B, F, H, W = source_latent.pre_latent.size()
        if chosen_side_idx == 0:
            tensor = target_latent.pre_latent[:, :, :, W - 2 * max_width: W - max_width]
        elif chosen_side_idx == 1:
            tensor = target_latent.pre_latent[:, :, :, max_width: 2 * max_width]
        elif chosen_side_idx == 2:
            tensor = target_latent.pre_latent[:, :, max_width: 2 * max_width, :]
        else:
            tensor = target_latent.pre_latent[:, :, H - 2 * max_width: H - max_width, :]
        rotation_value = TILING_ROTATION_MATRIX[side_source_id][chosen_side_idx]
        rotated_tensor = torch.rot90(tensor, rotation_value, [2, 3])
        _write_blended(source_latent.post_latent, rotated_tensor,
                       side_source_id, 0, max_width, B, F, H, W)
    return latents_arr


def apply_random_padding_constraint_blended(latents_arr, groups, max_width=10):
    for key, val in groups.items():
        target_latent_idx = val['target_latent_idx']
        target_side_idx = val['target_side_idx']
        len_target = len(target_latent_idx)
        if len_target <= 1:
            continue
        random_idx = random.randint(0, len_target - 1)
        source_latent_idx = target_latent_idx[random_idx]
        source_side_idx = target_side_idx[random_idx]
        latent = latents_arr[source_latent_idx]
        tensor_slice = get_tensor_slice_from_latent_and_side_idx(
            latent=latent.post_latent, side_idx=source_side_idx,
            max_width=0, max_replica_width=max_width)
        for lat_idx, side_idx in zip(target_latent_idx, target_side_idx):
            if source_latent_idx == lat_idx and source_side_idx == side_idx:
                continue
            rotation_value = SIMILARITY_ROTATION_MATRIX[source_side_idx][side_idx]
            rotated_tensor_slice = torch.rot90(tensor_slice, rotation_value, [2, 3])
            current_latent = latents_arr[lat_idx]
            B, F, H, W = latent.post_latent.size()
            _write_blended(current_latent.post_latent, rotated_tensor_slice,
                           side_idx, 0, max_width, B, F, H, W)
    return latents_arr


# ---------------------------------------------------------------------------
# DiffDiff seam map (same as baseline)
# ---------------------------------------------------------------------------

def make_seam_map(h, w, max_width, band, device, dtype):
    m = torch.ones((h, w), device=device, dtype=dtype)
    content_w = w - 2 * max_width
    m[:, :max_width] = 0.0
    m[:, max_width + content_w:] = 0.0
    b = min(band, content_w // 2)
    if b > 0:
        ramp = torch.linspace(0, 1, b, device=device, dtype=dtype)
        m[:, max_width:max_width + b] = ramp.unsqueeze(0)
        m[:, max_width + content_w - b:max_width + content_w] = ramp.flip(0).unsqueeze(0)
    return m


# ---------------------------------------------------------------------------
# Main loop (identical to baseline except SC/TC calls)
# ---------------------------------------------------------------------------

OUT_DIR = "outputs/rotation_gradient_blend"
os.makedirs(OUT_DIR, exist_ok=True)

for name, pa, pb in PAIRS:
    print(f"\n=== {name} ===")
    img_a = Image.open(f"inputs/{name}_A.png").convert("RGB")
    img_b_orig = Image.open(f"inputs/{name}_B.png").convert("RGB")
    img_b = img_b_orig.rotate(90, expand=True)
    print(f"  A: {img_a.size}, B rotated: {img_b.size}")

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

        # --- Blended SC (instead of hard-copy) ---
        latents_arr = apply_similarity_constraint_blended(
            latents_arr, i, groups=graph_groups,
            max_width=MAX_WIDTH, max_replica_width=MAX_REPLICA_WIDTH)
        for latent in latents_arr:
            latent.clone_post_latents()
        # --- Blended TC (instead of hard-copy) ---
        latents_arr = tile_blended(latents_arr, i, groups=graph_groups, max_width=MAX_WIDTH)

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

    # Post-loop
    latents_arr = apply_similarity_constraint_blended(
        latents_arr, total_steps, groups=graph_groups,
        max_width=MAX_WIDTH, max_replica_width=MAX_REPLICA_WIDTH)
    for latent in latents_arr:
        latent.clone_post_latents()
    latents_arr = tile_blended(latents_arr, total_steps, groups=graph_groups, max_width=MAX_WIDTH)
    latents_arr = apply_random_padding_constraint_blended(
        latents_arr, groups=graph_groups, max_width=MAX_WIDTH)

    # Decode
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

    inp_row = np.concatenate([np.array(img_a) / 255., np.array(img_b) / 255.], axis=1)
    tiled_row = np.concatenate([latents_arr[0].image, latents_arr[1].image], axis=1)
    grid = np.concatenate([inp_row, tiled_row], axis=0)
    out_path = f"{OUT_DIR}/{name}_tiled.png"
    plt.imsave(out_path, np.clip(grid, 0, 1))
    print(f"\nsaved {out_path}")
    torch.cuda.empty_cache(); gc.collect()

print("\nDone!")
