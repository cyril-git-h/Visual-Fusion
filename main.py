import torch
from PIL import Image
from typing import Optional
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from io import BytesIO
import argparse
import numpy as np
from diffusers import StableDiffusionPipeline, DDIMScheduler, AutoencoderKL, UNet2DConditionModel
from transformers import CLIPVisionModel, CLIPImageProcessor
import torch.nn as nn
from pathlib import Path
from huggingface_hub import hf_hub_download
import os
import logging
from torch.cuda.amp import autocast
import sys
from tqdm import tqdm
import yaml

# ================ CONSTANTS ================
MAX_FILE_SIZE_MB = 20
SUPPORTED_FORMATS = ['JPEG', 'PNG', 'WEBP', 'JPG']
DEFAULT_GUIDANCE = 7.5
DEFAULT_STEPS = 50
DEFAULT_RESOLUTION = 512
MIN_SLERP_T = 0.0
MAX_SLERP_T = 1.0
REQUEST_TIMEOUT = 15
# ===========================================

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("visual_fusion.log")
    ]
)
logger = logging.getLogger(__name__)

# Initialize device
device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {device}")

# Initialize pipelines (lazily loaded)
text_pipe = None
image_pipe = None


class ProjectionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(1024, 768)

    def forward(self, x):
        return self.proj(x)


class CustomImageVariationSystem:
    def __init__(self, vae, image_encoder, unet, scheduler, feature_extractor, seq_len: int = 77, vram_saver: bool = False):
        self.vae = vae
        self.image_encoder = image_encoder
        self.unet = unet
        self.scheduler = scheduler
        self.feature_extractor = feature_extractor
        self.image_proj_model = ProjectionModel()
        self.seq_len = seq_len
        self.device = device

        # VRAM-friendly dtypes on CUDA
        if torch.cuda.is_available():
            if vram_saver:
                # half precision for big modules
                self.vae = self.vae.to(dtype=torch.float16)
                self.unet = self.unet.to(dtype=torch.float16)
            else:
                self.vae = self.vae.to(dtype=torch.float16)  # still helpful
                self.unet = self.unet.to(dtype=torch.float16)

        # Move models to device
        self.vae.to(self.device)
        self.image_encoder.to(self.device)
        self.unet.to(self.device)
        # ensure projection dtype matches unet dtype when using CUDA
        # - UNet/VAE may be converted to float16 above for VRAM savings.
        # - Keep projection module on same device and cast to UNet dtype to avoid mixed-dtype ops.
        if torch.cuda.is_available():
            target_dtype = self.unet.dtype if hasattr(self.unet, "dtype") else torch.float16
            target_device = torch.device(self.device)
            # move module to correct device then cast parameters to target dtype
            self.image_proj_model.to(device=target_device).to(dtype=target_dtype)
        else:
            self.image_proj_model.to(self.device)

        # Optional: VAE slicing/tiling for lower memory
        if hasattr(self.vae, "enable_slicing"):
            self.vae.enable_slicing()
        if hasattr(self.vae, "enable_tiling"):
            self.vae.enable_tiling()

        # Optional: xformers attention if installed
        try:
            if hasattr(self.unet, "enable_xformers_memory_efficient_attention"):
                self.unet.enable_xformers_memory_efficient_attention()
        except Exception:
            pass

    def load_projection(self, state_dict):
        """
        Load projection state dict into the projection module.
        Cast weights to the UNet/target dtype when running on CUDA to avoid
        mixed-dtype overhead and numerical mismatch between projection and UNet/VAE.
        """
        # If running on CUDA, align projection weights dtype to the UNet dtype (or fp16 fallback)
        if torch.cuda.is_available():
            target_dtype = self.unet.dtype if hasattr(self.unet, "dtype") else torch.float16
            # Cast tensors in the incoming state_dict to target dtype & device where possible
            casted_state = {}
            target_device = torch.device(self.device)
            for k, v in state_dict.items():
                if isinstance(v, torch.Tensor):
                    # move to correct device and dtype
                    casted_state[k] = v.to(device=target_device, dtype=target_dtype)
                else:
                    casted_state[k] = v
            self.image_proj_model.load_state_dict(casted_state, strict=False)
            # ensure module itself is on the right device/dtype
            self.image_proj_model.to(device=target_device).to(dtype=target_dtype)
        else:
            # CPU path: keep original dtypes but move module to device
            self.image_proj_model.load_state_dict(state_dict, strict=False)
            self.image_proj_model.to(self.device)

        return self

    @torch.inference_mode()
    def __call__(
        self,
        image_embeds: torch.FloatTensor,
        height: int = 512,
        width: int = 512,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        generator: Optional[torch.Generator] = None,
    ):
        # image_embeds: [D] or [B, D] or [B, 1, D]
        image_embeds = image_embeds.to(self.device)
        if image_embeds.dim() == 1:
            image_embeds = image_embeds.unsqueeze(0)             # [1, D]
        if image_embeds.dim() == 2:
            image_embeds = image_embeds.unsqueeze(1)             # [B, 1, D]
        # project to 768 and repeat to 77 tokens
        projected = self.image_proj_model(image_embeds)           # [B, 1, 768]
        projected = projected.repeat(1, self.seq_len, 1)          # [B, 77, 768]

        # unconditional (zeros) for CFG
        uncond = torch.zeros_like(projected)                      # [B, 77, 768]
        cond = torch.cat([uncond, projected], dim=0)              # [2B, 77, 768]

        # Prepare latents
        latent_shape = (projected.shape[0], self.unet.config.in_channels, height // 8, width // 8)
        latents = torch.randn(latent_shape, generator=generator, device=self.device, dtype=self.unet.dtype)

        # Timesteps on the right device
        self.scheduler.set_timesteps(num_inference_steps, device=self.device)
        timesteps = self.scheduler.timesteps
        
        # choose context manager: autocast on CUDA, no_grad otherwise
        if torch.cuda.is_available():
            inference_ctx = autocast
        else:
            inference_ctx = torch.no_grad

        for t in timesteps:
            latent_model_input = torch.cat([latents] * 2)
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)

            # run unet under autocast/no_grad
            with inference_ctx():
                noise_pred = self.unet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=cond,
                ).sample

            # CFG
            noise_uncond, noise_cond = noise_pred.chunk(2)
            noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)

            latents = self.scheduler.step(noise_pred, t, latents).prev_sample

        # Decode
        with inference_ctx():
            latents = latents / self.vae.config.scaling_factor
            image = self.vae.decode(latents).sample
            image = (image / 2 + 0.5).clamp(0, 1)
        image = image.float().cpu().permute(0, 2, 3, 1).numpy()
        image = (image[0] * 255).astype(np.uint8)
        return Image.fromarray(image)


def get_image_pipe():
    global image_pipe
    if image_pipe is None:
        try:
            logger.info("Loading high-quality image variation system...")

            vision_model = CLIPVisionModel.from_pretrained(
                "lambdalabs/sd-image-variations-diffusers",
                subfolder="image_encoder"
            )
            feature_extractor = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14")
            unet = UNet2DConditionModel.from_pretrained(
                "lambdalabs/sd-image-variations-diffusers", subfolder="unet"
            )
            vae = AutoencoderKL.from_pretrained(
                "lambdalabs/sd-image-variations-diffusers", subfolder="vae"
            )
            scheduler = DDIMScheduler.from_pretrained(
                "lambdalabs/sd-image-variations-diffusers", subfolder="scheduler"
            )

            vram_saver = "--vram-saver" in sys.argv or "--offload" in sys.argv
            image_pipe = CustomImageVariationSystem(
                vae=vae, image_encoder=vision_model, unet=unet,
                scheduler=scheduler, feature_extractor=feature_extractor,
                seq_len=77, vram_saver=vram_saver
            )

            # Try to load CLIP visual projection to 768
            try:
                projection_path = hf_hub_download(
                    repo_id="lambdalabs/sd-image-variations-diffusers",
                    filename="pytorch_model.bin",
                    subfolder="image_encoder"
                )
                state_dict = torch.load(projection_path, map_location="cpu")
                w = state_dict.get("visual_projection.weight", None)
                b = state_dict.get("visual_projection.bias", None)
                proj = {}
                if w is not None:
                    proj["proj.weight"] = w
                if b is not None:
                    proj["proj.bias"] = b
                if proj:
                    image_pipe.load_projection(proj)
                else:
                    logger.warning("visual_projection.* not found; using randomly-initialized projection")
            except Exception as e:
                logger.warning(f"Projection load failed ({e}); using randomly-initialized projection")

            logger.info("High-quality system loaded successfully")
        except Exception as e:
            logger.error(f"System loading failed: {str(e)}")
            raise
    return image_pipe

def get_text_pipe():
    global text_pipe
    if text_pipe is None:
        try:
            logger.info("Loading text-to-image pipeline...")
            text_pipe = StableDiffusionPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                safety_checker=None  # Disable if not needed
            ).to(device)
            logger.info("Text pipeline loaded successfully")
        except Exception as e:
            logger.error(f"Text pipeline loading failed: {str(e)}")
            raise
    return text_pipe


# Image preparation transform (using pipeline's feature extractor)
def prepare_for_encoder(image):
    """Prepare image for CLIP encoder"""
    pipe = get_image_pipe()
    inputs = pipe.feature_extractor(images=image, return_tensors="pt")
    return inputs.pixel_values.squeeze(0)


def requests_retry_session(retries=3, backoff_factor=0.3):
    """Create a requests session with retry capabilities"""
    session = requests.Session()
    retry = Retry(
        total=retries, read=retries, connect=retries,
        backoff_factor=backoff_factor,
        status_forcelist=(500, 502, 504),
        allowed_methods=frozenset(["GET"])
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def load_image(source):
    """Load image from URL or local file with validation"""
    try:
        # Validate image source
        if not source:
            raise ValueError("Empty image source provided")

        if source.startswith(("http:", "https:")):
            response = requests_retry_session().get(source, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            if 'image' not in response.headers.get('Content-Type', ''):
                raise ValueError("URL does not contain image data")
            img = Image.open(BytesIO(response.content))
        else:
            if not os.path.exists(source):
                raise FileNotFoundError(f"File not found: {source}")
            if os.path.getsize(source) > MAX_FILE_SIZE_MB * 1024 * 1024:
                raise ValueError(f"Image file too large (max {MAX_FILE_SIZE_MB}MB)")
            img = Image.open(source)

        # Validate and convert image
        if img.format.upper() not in SUPPORTED_FORMATS:
            logger.warning(f"Unsupported format: {img.format}. Converting to RGB")

        return img.convert("RGB")

    except requests.exceptions.RequestException as e:
        logger.error(f"Network error loading {source}: {str(e)}")
        raise
    except (FileNotFoundError, ValueError) as e:
        logger.error(f"Input error: {str(e)}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error loading {source}: {str(e)}")
        raise


def get_clip_embedding(images):
    pipe = get_image_pipe()
    if not isinstance(images, list):
        images = [images]

    # Batch processing
    inputs = torch.stack(images).to(device)
    with torch.no_grad():
        output = pipe.image_encoder(pixel_values=inputs)
        embeddings = output.pooler_output  # or output.last_hidden_state.mean(dim=1)
    return [emb.detach().cpu() for emb in embeddings]


def blend_embeddings(embeddings, mode="average", weights=None, t=0.5):
    """Blend embeddings using different techniques"""
    try:
        # Validate SLERP parameter
        if mode == "slerp" and not (MIN_SLERP_T <= t <= MAX_SLERP_T):
            raise ValueError(f"SLERP t must be between {MIN_SLERP_T} and {MAX_SLERP_T}")

        if mode == "average":
            return torch.mean(torch.stack(embeddings), dim=0)

        elif mode == "weighted":
            if not weights or len(weights) != len(embeddings):
                raise ValueError("Weights must match number of images")

            # Normalize weights if needed
            weight_sum = sum(weights)
            if abs(weight_sum - 1.0) > 0.01:
                logger.warning(f"Weights sum to {weight_sum:.2f}, normalizing to 1.0")
                weights = [w / weight_sum for w in weights]

            weights_tensor = torch.tensor(weights).view(-1, 1)
            return torch.sum(weights_tensor * torch.stack(embeddings), dim=0)

        elif mode == "slerp":
            if len(embeddings) != 2:
                raise ValueError("SLERP requires exactly two images")
            return slerp(t, embeddings[0], embeddings[1])

        elif mode == "fourier":
            return fourier_phase_blend(embeddings)

        elif mode == "pca":
            return pca_fusion(embeddings)

        else:
            raise ValueError(f"Unsupported blend mode: {mode}")

    except (ValueError, RuntimeError) as e:
        logger.error(f"Blending error: {str(e)}")
        raise
    except Exception as e:
        logger.error(f"Unexpected blending error: {str(e)}")
        raise


def slerp(t, v0, v1, eps=1e-8):
    """Spherical linear interpolation between two vectors"""
    # Fixed normalization with parentheses
    v0_norm = v0 / (torch.norm(v0, dim=-1, keepdim=True) + eps)
    v1_norm = v1 / (torch.norm(v1, dim=-1, keepdim=True) + eps)

    dot = (v0_norm * v1_norm).sum(-1)
    dot = torch.clamp(dot, -1.0, 1.0)

    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)

    if sin_omega < eps:
        return (1 - t) * v0 + t * v1

    # Fixed return expression with parentheses
    return (
            (torch.sin((1.0 - t) * omega) / sin_omega) * v0 +
            (torch.sin(t * omega) / sin_omega) * v1
    )


def fourier_phase_blend(embeddings):
    try:
        vecs = []
        for emb in embeddings:
            v = emb.clone().detach().to(torch.complex64)
            if v.ndim != 1:
                v = v.flatten()
            vecs.append(torch.fft.fft(v))
        mags = [torch.abs(f) for f in vecs]
        phases = [f / (m + 1e-8) for f, m in zip(vecs, mags)]
        fused = torch.stack(mags).mean(0) * torch.stack(phases).mean(0)
        out = torch.fft.ifft(fused).real
        return out  # [D]
    except Exception as e:
        logger.error(f"Fourier blend failed: {str(e)}")
        return torch.mean(torch.stack(embeddings), dim=0)

def pca_fusion(embeddings):
    try:
        X = torch.stack(embeddings, dim=0)   # [N, D]
        mean = X.mean(dim=0, keepdim=True)   # [1, D]
        C = X - mean                         # [N, D]
        cov = (C.T @ C) / C.shape[0]
        cov = cov + torch.eye(cov.size(0), device=cov.device) * 1e-5
        evals, evecs = torch.linalg.eigh(cov)
        idx = evals.argsort(descending=True)
        evecs = evecs[:, idx]
        Z = C @ evecs                        # [N, D] principal coords
        z_mean = Z.mean(dim=0, keepdim=True) # [1, D]
        blended = z_mean @ evecs.T + mean    # [1, D]
        return blended.squeeze(0)            # [D]
    except Exception as e:
        logger.error(f"PCA fusion failed: {str(e)}")
        return torch.mean(torch.stack(embeddings), dim=0)


def generate_from_prompt(prompt, output_path, guidance_scale, num_steps, seed, resolution):
    """Generate image from text prompt"""
    pipe = get_text_pipe()
    try:
        # Set seed for reproducibility
        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        # prefer torch.device objects for clarity and correctness
        dev = torch.device(device)
        generator = torch.Generator(device=dev).manual_seed(seed) if seed else None

        with autocast() if "cuda" in device else torch.no_grad():
            result = pipe(
                prompt=prompt,
                guidance_scale=guidance_scale,
                num_inference_steps=num_steps,
                generator=generator,
                height=resolution,
                width=resolution
            )
            image = result.images[0]

            # Save output
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(output_path)
            return image

    except torch.cuda.OutOfMemoryError:
        logger.error("CUDA out of memory during text-to-image generation!")
        logger.info("Try: 1) Reduce --resolution 2) Lower --steps 3) Add --offload")
        raise
    except Exception as e:
        logger.error(f"Text-to-image generation failed: {str(e)}")
        raise


def enable_model_offloading():
    """Enable sequential CPU offloading for memory efficiency"""
    try:
        for pipe in [image_pipe, text_pipe]:
            if pipe and hasattr(pipe, "enable_sequential_cpu_offload"):
                pipe.enable_sequential_cpu_offload()
                logger.info("Enabled sequential CPU offloading")
    except Exception as e:
        logger.error(f"Offloading failed: {str(e)}")


def check_vram_usage(num_images):
    if not torch.cuda.is_available():
        return
    free_b, total_b = torch.cuda.mem_get_info()
    free = free_b / (1024 ** 3)
    total = total_b / (1024 ** 3)
    # very rough estimate
    required = 3.0 + num_images * 0.25
    if required > free:
        logger.warning(f"VRAM may be insufficient. Est ~{required:.1f}GB required; ~{free:.1f}GB free of {total:.1f}GB.")
        logger.info("Try: --vram-saver, lower --resolution/--steps, or --offload")

def parse_arguments():
    """Parse command-line arguments with detailed help"""
    parser = argparse.ArgumentParser(
        description="Visual Fusion Generator: Create novel images by blending multiple inputs using CLIP embeddings",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Input parameters
    parser.add_argument("images", nargs="*", help="Input images (URLs or file paths)")
    parser.add_argument("--config", type=str, help="Path to YAML configuration file")

    # Blending parameters
    parser.add_argument("--mode", choices=["average", "weighted", "slerp", "fourier", "pca"],
                        default="average", help="Blending technique")
    parser.add_argument("--weights", nargs="+", type=float,
                        help="Weights for weighted blending (automatically normalized)")
    parser.add_argument("--t", type=float, default=0.5,
                        help=f"Interpolation value for SLERP ({MIN_SLERP_T}-{MAX_SLERP_T})")

    # Output parameters
    parser.add_argument("--output", default="fusion_result.jpg",
                        help="Output file name or pattern")
    parser.add_argument("--guidance", type=float, default=DEFAULT_GUIDANCE,
                        help="Guidance scale (3-20)")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                        help="Number of diffusion steps (20-100)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducibility")
    parser.add_argument("--prompt", type=str, default=None,
                        help="Optional text prompt to guide generation")
    parser.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION,
                        choices=[256, 384, 512, 768],
                        help="Output resolution (requires VRAM)")
    parser.add_argument("--num-outputs", type=int, default=1,
                        help="Number of variations to generate")

    # Performance parameters
    parser.add_argument("--offload", action="store_true",
                        help="Enable sequential CPU offloading for low VRAM")
    parser.add_argument("--vram-saver", action="store_true",
                        help="Enable aggressive memory saving techniques")

    # Example usage in help
    parser.epilog = (
        "Examples:\n"
        "  Basic fusion: visual_fusion.py cat.jpg painting.jpg\n"
        "  Weighted blend: visual_fusion.py img1.jpg img2.jpg --mode weighted --weights 0.7 0.3\n"
        "  SLERP animation: visual_fusion.py fire.jpg ice.jpg --mode slerp --t 0.6\n"
        "  Prompt-guided: visual_fusion.py forest.jpg --prompt 'mystical enchanted forest'"
    )

    return parser.parse_args()


def load_config(config_path):
    """Load configuration from YAML file"""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"Loaded configuration from {config_path}")
        return config
    except Exception as e:
        logger.error(f"Error loading config {config_path}: {str(e)}")
        return {}


def prepare_inputs(args):
    """Load and process input images"""
    images = []
    tensors = []

    if not args.images and not args.prompt:
        logger.error("No input images or prompt provided!")
        return None, None

    if args.images:
        logger.info("\nProcessing images:")
        for source in tqdm(args.images, desc="Loading images"):
            try:
                img = load_image(source)
                logger.info(f"  {source} ({img.size[0]}x{img.size[1]})")
                tensor_img = prepare_for_encoder(img)

                images.append(img)
                tensors.append(tensor_img)
            except Exception as e:
                logger.error(f"Processing aborted for {source}")
                return None, None

    return images, tensors


def compute_blending(args, tensors):
    """Compute blended embeddings from input tensors"""
    if not tensors:
        return None

    try:
        # Batch process embeddings
        logger.info("\nExtracting CLIP embeddings...")
        embeddings = get_clip_embedding(tensors)

        # Blend embeddings
        logger.info(f"Blending {len(embeddings)} embeddings ({args.mode} mode)...")
        blended = blend_embeddings(
            embeddings,
            mode=args.mode,
            weights=args.weights,
            t=args.t
        )
        return blended
    except Exception as e:
        logger.error("Blending failed: " + str(e))
        return None


def generate_outputs(args, blended_embedding):
    """Generate final output images from either a blended embedding or a text prompt."""
    output_files = []

    # Validate generation parameters (soft checks)
    if not (1 <= args.guidance <= 30):
        logger.warning("Guidance scale is typically best between 3–20.")
    if not (10 <= args.steps <= 150):
        raise ValueError("Steps must be in range 10–150")
    if args.guidance > 15:
        logger.warning("⚠️ High guidance scale may produce artifacts or over-guided outputs")

    # Decide pipeline
    use_image_pipe = blended_embedding is not None
    if use_image_pipe:
        logger.info("Generating from blended image embedding using image-variations pipeline...")
        pipe = get_image_pipe()
    elif args.prompt:
        logger.info(f"Generating from text prompt: '{args.prompt}' using text-to-image pipeline...")
        pipe = get_text_pipe()
    else:
        logger.error("No valid inputs for generation (no images to blend and no prompt).")
        return []

    # Normalize output filename handling
    base_out = args.output
    for i in tqdm(range(args.num_outputs), desc="Generating outputs"):
        # build output path
        output_path = base_out
        if args.num_outputs > 1:
            base, ext = os.path.splitext(base_out)
            output_path = f"{base}_{i + 1}{ext}"

        # set per-output seed for reproducibility if args.seed provided
        current_seed = args.seed + i if args.seed is not None else None
        # use a torch.device object rather than a string to avoid ambiguity
        dev = torch.device(device)
        generator = torch.Generator(device=dev).manual_seed(current_seed) if current_seed is not None else None

        try:
            if use_image_pipe:
                # Ensure blended_embedding shape is acceptable for the image pipe:
                emb = blended_embedding
                if not isinstance(emb, torch.Tensor):
                    emb = torch.tensor(emb)

                # If it's 1D -> [D], make [1, D]; if it's already [1, D] keep it
                if emb.dim() == 1:
                    emb = emb.unsqueeze(0)

                # call CustomImageVariationSystem (__call__ returns a PIL.Image)
                image = pipe(
                    image_embeds=emb,
                    height=args.resolution,
                    width=args.resolution,
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance,
                    generator=generator
                )

                # If the custom pipe returns an object with .images list, adapt; otherwise assume PIL
                if hasattr(image, "images"):
                    pil = image.images[0]
                elif isinstance(image, list) and isinstance(image[0], Image.Image):
                    pil = image[0]
                else:
                    pil = image  # CustomImageVariationSystem returns PIL.Image

            else:
                # text path -> StableDiffusionPipeline returns .images
                result = pipe(
                    prompt=args.prompt,
                    guidance_scale=args.guidance,
                    num_inference_steps=args.steps,
                    generator=generator,
                    height=args.resolution,
                    width=args.resolution
                )
                pil = result.images[0]

            # Save output
            output_path_obj = Path(output_path)
            output_path_obj.parent.mkdir(parents=True, exist_ok=True)
            pil.save(output_path_obj)
            output_files.append(str(output_path_obj))
            logger.info(f"Saved output: {output_path_obj}")

        except Exception as e:
            logger.error(f"Generation failed for output {i+1}: {e}", exc_info=True)
            # Continue to next iteration instead of aborting all outputs
            continue

    return output_files


def main():
    # Parse arguments and load config
    args = parse_arguments()

    if args.config:
        config = load_config(args.config)
        # Override arguments with config values
        for key, value in config.items():
            if hasattr(args, key):
                setattr(args, key, value)

    # Enable offloading if requested
    if args.offload:
        enable_model_offloading()

    # Check VRAM if using GPU
    if device == "cuda":
        check_vram_usage(len(args.images))

    # Prepare inputs
    images, tensors = prepare_inputs(args)
    if not images and not args.prompt:
        return

    # Compute blending
    blended = compute_blending(args, tensors)

    # Generate outputs
    output_files = generate_outputs(args, blended)

    # Final report
    if output_files:
        logger.info(f"\n✅ Fusion complete! Saved {len(output_files)} results:")
        for path in output_files:
            logger.info(f"  - {os.path.abspath(path)}")

        if args.mode == "fourier":
            logger.info("Tip: Fourier mode excels at texture/material blending")
        elif args.mode == "pca":
            logger.info("Tip: PCA mode preserves dominant visual features")
    else:
        logger.warning("No outputs generated")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\nProcess interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.exception(f"Unexpected error: {str(e)}")
        sys.exit(1)