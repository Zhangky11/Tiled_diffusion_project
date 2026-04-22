# CLAUDE.md

Guidance for Claude Code when working in this repo.

## Project

Tiled Diffusion (CVPR 2025, arXiv:2412.15185) — seamless tileable images via latent-space constraints on SD1.5. The upstream repo supports text2img / img2img / DiffDiff across SD1.5/SDXL/SD3/ControlNet. **Our current work only uses the SD1.5 DiffDiff path**, extended to handle tiles whose content is rotated 90° relative to each other (orientation-mismatched tiling).

## Environment Setup

```bash
conda create -n td python==3.10
conda activate td
pip install -r requirements.txt
export HF_HOME=/mydata/cache/huggingface      # weights go on /mydata (root is 12GB)
cd /users/kyzhang/CV_final/tiled-diffusion
```

**GPU = Tesla P100 12GB.** VAE must be cast to fp16 to avoid OOM on padded latents; UNet/text_encoder stay fp32. All demo scripts already contain this monkey-patch:
```python
model.vae = model.vae.half()
model.vae.enable_slicing(); model.vae.enable_tiling()
_orig_encode, _orig_decode = model.vae.encode, model.vae.decode
model.vae.encode = lambda x, **kw: _orig_encode(x.to(dtype=torch.float16), **kw)
model.vae.decode = lambda x, **kw: _orig_decode(x.to(dtype=torch.float16), **kw)
```

Headless: `matplotlib.use("Agg")` before pyplot import (already in all demo scripts).

## Reproducing Upstream Demos

```bash
python demo_min.py              # Minimal text2img many-to-many sanity check
python gen_inputs.py            # Generate brick/forest/mountain A+B pairs → inputs/
python demo_img2img_tiling.py   # img2img one-to-one tiling → outputs/img2img/
python demo_diffdiff_tiling.py  # DiffDiff one-to-one tiling → outputs/diffdiff/
```

Input pairs live in `inputs/{brick,forest,mountain}_{A,B}.png`. Prompts for each pair are hard-coded at the top of every demo script.

## Rotation-Concat Task (current focus)

Goal: given two images A and B with perpendicular content orientation (B is A's partner rotated 90°), produce a tiling where the two sit side-by-side and the seam looks natural.

### Scripts (run in order of the experiment history)

| Script | Output dir | What it does |
|---|---|---|
| `baseline_rotate90_concat.py` | `outputs/rotation_baseline/` | No-model baseline: just `np.concatenate([A, rot90(B)])`. Reference for how bad the raw seam looks. |
| `baseline_rotate90_tiled_img2img.py` | `outputs/rotation_baseline/` | img2img tiling path with rotated B. |
| `demo_diffdiff_rotation.py` | `outputs/rotation_diffdiff_baseline/` | **Main baseline.** DiffDiff tiling with B rotated 90°; uses a seam map (`make_seam_map`, BAND=16) so only the seam region re-diffuses. Output row1=`[A \| rot90(B)]`, row2=`[tiled_I1 \| tiled_I2]`. |
| `demo_rotation_gradient_blend.py` | `outputs/rotation_gradient_blend/` | Variant of the above: softens SC/TC hard-copy by a linear ramp (`BLEND_MIN=0.3`) so the direction jump is less abrupt. Does **not** modify `latent_handler.py` — overrides SC/TC inline. |
| `demo_rotation_seam_inpaint.py` | `outputs/rotation_seam_inpaint/` | Post-hoc attempt: run vanilla SD1.5 inpainting over a 128px seam mask on the concat image. **Failed** — SD1.5 has no inductive bias for "this is a directional transition", so it hallucinates text / foreign textures into the mask. Kept for reference. |

### Fixed parameters across rotation experiments

`MAX_WIDTH=32`, `MAX_REPLICA_WIDTH=5`, `INFERENCE_STEPS=30`, `SEED=151`, `CFG_SCALE=7.5`, `BAND=16`, scheduler=`ddim`. User-confirmed: **DiffDiff parameters are fixed** — don't tune them to "fix" the seam; any fix must happen outside DiffDiff generation.

### Open direction

The generative-inpainting approach is dead. Next candidate is classical multi-scale blending (Laplacian pyramid) over the seam region — wide-range low-freq blend (smooth color/luminance) + narrow-range high-freq blend (texture preserved). Not yet implemented; awaiting user go-ahead.

## Architecture

Upstream pipeline is `model.py::SDLatentTiling.__call__`. Per timestep:
```
SC (apply_similarity_constraint)  — writes pre_latent content edge (max_replica_width px)
clone pre_latent → post_latent
TC (tile)                         — writes post_latent padding zone (max_width px)
UNet(post_latent) → scheduler.step → new pre_latent
```
After the loop: final SC + TC + Random Padding Constraint, then decode.

- `latent_class.py::LatentClass` — each tile holds `pre_latent` (canonical) and `post_latent` (clone + TC padding). `side_id` is a 4-list for Right/Left/Up/Down connectivity group IDs; `side_dir` ∈ {"cw","ccw"}.
- `latent_handler.py::LatentHandler` — SC / TC / random-padding logic. Hard-copies strips between tiles. The gradient-blend demo overrides these inline rather than editing the file.
- `config.py` — `SIMILARITY_ROTATION_MATRIX`, `TILING_ROTATION_MATRIX` handle the geometric transform when copying between sides.
- `utils.py::generate_graph_groups` — builds the connectivity dict keyed by `"{latent_idx}_{side_idx}"`.
- **Side index convention:** 0=Right, 1=Left, 2=Up, 3=Down.
- **DiffDiff** (`demo_diffdiff_tiling.py`, and our rotation variants): each step does `pre_latent = owm[i] * mask + pre_latent * (1-mask)` before SC. High map values lock pixels to noised original; low values allow free denoising. `original_with_noise` is pre-computed for every timestep.
