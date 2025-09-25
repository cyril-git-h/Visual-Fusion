# Visual Fusion — README

**Visual Fusion** is a CLI tool that blends visual inputs (images) by extracting CLIP embeddings and using them to condition Stable Diffusion-style generation. The project supports multiple blending strategies (average, weighted, SLERP, Fourier phase fusion, PCA fusion) and offers both image-to-image *variation/fusion* and plain text prompt generation.

---

## Features

- Load images from local files or URLs with retry and validation.
- Extract CLIP visual embeddings using a large CLIP vision encoder.
- Multiple embedding fusion modes:
  - `average` — simple mean of embeddings.
  - `weighted` — user-provided weights (auto-normalized).
  - `slerp` — spherical interpolation between two embeddings (animation-style blends).
  - `fourier` — phase-aware Fourier blending for texture/material mixing.
  - `pca` — PCA-based fusion that retains dominant visual axes.
- Generate final images by projecting fused embeddings into a Stable Diffusion prompt embedding space and running the diffusion pipeline.
- Optional: text-only generation via `--prompt` (Stable Diffusion v1.5).
- VRAM-friendly options: `--offload` (sequential CPU offload) and `--vram-saver` (aggressive dtype/tiling).
- Logging to `visual_fusion.log` with helpful warnings and troubleshooting tips.

---

## Requirements

- Python 3.10+ (recommended)
- GPU with CUDA for reasonable performance; CPU mode available but slow.

Install dependencies:

```bash
pip install -r requirements.txt
```

> The included `requirements.txt` pins tested versions used with this script. If you use a different environment, upgrade carefully (especially `torch`, `diffusers`, and `transformers`).

If you need to access private Hugging Face assets or increase API permissions, set your token:

```bash
export HUGGINGFACE_HUB_TOKEN=your_token_here
# or on Windows (PowerShell):
# $env:HUGGINGFACE_HUB_TOKEN = 'your_token_here'
```

---

## Quick usage

Basic fusion from two local images:

```bash
python visual_fusion.py cat.jpg painting.jpg --output fused.jpg
```

Weighted blend (weights will be normalized automatically):

```bash
python visual_fusion.py img1.jpg img2.jpg --mode weighted --weights 0.7 0.3 --output weighted.jpg
```

SLERP between two images (use `--t` between 0.0 and 1.0):

```bash
python visual_fusion.py fire.jpg ice.jpg --mode slerp --t 0.6 --output slerp.jpg
```

Generate from text prompt (no input images required):

```bash
python visual_fusion.py --prompt "mystical enchanted forest" --output prompt_forest.jpg
```

Multiple outputs / variations:

```bash
python visual_fusion.py a.jpg b.jpg --num-outputs 3 --seed 42 --output result.jpg
# This produces result_1.jpg, result_2.jpg, result_3.jpg
```

---

## Advanced options

- `--resolution` — output image size (256, 384, 512, 768). Higher values require more VRAM.
- `--guidance` — classifier-free guidance scale (recommended 3–15).
- `--steps` — diffusion steps (20–150). More steps increase quality but slow down inference.
- `--offload` — enable sequential CPU offloading if running low on GPU memory.
- `--vram-saver` — reduces dtype/activations; may reduce fidelity.
- `--config path/to/config.yaml` — load and override script arguments from a YAML file.

Example YAML config (`config.yaml`):

```yaml
mode: weighted
weights: [0.6, 0.4]
guidance: 8.0
steps: 50
resolution: 512
output: myfusion.jpg
```

Run with config:

```bash
python visual_fusion.py img1.jpg img2.jpg --config config.yaml
```

---

## Tips & Troubleshooting

- If you see `CUDA out of memory`, try:
  1. Smaller `--resolution` (e.g., 256 or 384).
  2. Lower `--steps`.
  3. Use `--vram-saver` or `--offload`.
- For stable/consistent outputs use `--seed <int>`.
- If `hf_hub_download` fails due to permissions, ensure `HUGGINGFACE_HUB_TOKEN` is set or the resource is public.
- `visual_fusion.log` contains detailed loading, blending and generation messages—start there for debugging.

---

## Limitations

- CPU-only execution is **very** slow for diffusion generation.
- Some pre-trained weights or projection keys may be missing; in that case the script falls back to a randomly initialized projection layer (you will see a warning in logs).
- Quality depends on the base image variation model (`lambdalabs/sd-image-variations-diffusers`) and Stable Diffusion checkpoint (`runwayml/stable-diffusion-v1-5`).

---

## Development & Contribution

- Feel free to open issues or request features.
- Areas that can be improved:
  - Support additional text-conditioned decoders / LoRA adapters
  - Better multi-image batching and progressive blending
  - GUI front-end or REST API wrapper

---

## License

This repository is provided as-is for personal and research use.
