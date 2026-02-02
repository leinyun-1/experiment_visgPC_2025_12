"""
SD1.5 手动推理脚本
需求：
1. 使用本地 SD1.5 模型（路径：c:\\Users\\test\\Desktop\\ckpt\\stable-diffusion-xl-base-1.0）
2. 使用 DDIM 调度器并支持 inversion（可从任意 timestep 开始，支持“非 1000 → 0” 的反向时间）
3. 使用 for 循环配合 VAE/UNet 等底层 API，禁止直接使用 pipeline
4. Inpainting：每次去噪后，将非 mask 区域替换为对应噪声等级的原图区域，可通过开关启用
5. Inversion：可选从带噪图像开始推理
"""

import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer





def _resolve_dtype(device: str, cfg) -> torch.dtype:
    torch_device = torch.device(device)
    return cfg.dtype if torch_device.type == "cuda" else torch.float32


def _move_module(module: torch.nn.Module, device: str, dtype: torch.dtype) -> None:
    if module is None:
        return
    module.to(device=torch.device(device), dtype=dtype)


def _vae_scaling_factor(vae: AutoencoderKL) -> float:
    return float(getattr(getattr(vae, "config", None), "scaling_factor", 0.18215))


def _load_image(path: str, size: Tuple[int, int]) -> Image.Image:
    img = Image.open(path).convert("RGB")
    return img.resize(size, Image.LANCZOS)


def _load_mask(path: str, size: Tuple[int, int]) -> torch.Tensor:
    mask = Image.open(path).convert("L")
    mask = mask.resize(size, Image.NEAREST)
    mask = torch.from_numpy(np.array(mask)).float() / 255.0
    return (mask > 0.5).float()


def _prepare_latent_mask(mask: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
    mask = F.interpolate(
        mask.unsqueeze(0).unsqueeze(0),
        size=target_hw,
        mode="nearest",
    )
    return mask


def _image_to_latent(image: Image.Image, vae: AutoencoderKL, dtype: torch.dtype, device: str) -> torch.Tensor:
    arr = np.array(image).astype(np.float32) / 127.5 - 1.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
    scale = _vae_scaling_factor(vae)
    # needs_upcast = vae.dtype == torch.float16 and vae.config.force_upcast
    # if needs_upcast:
    #     orig_dtype = vae.dtype
    #     vae.to(dtype=torch.float32)
    with torch.no_grad():
        latent = vae.encode(tensor).latent_dist.sample() * scale
    # if needs_upcast:
    #     vae.to(dtype=orig_dtype)
    return latent


def _latent_to_image(latent: torch.Tensor, vae: AutoencoderKL) -> Image.Image:
    scale = _vae_scaling_factor(vae)
    latent = latent / scale
    needs_upcast = vae.dtype == torch.float16 and vae.config.force_upcast
    orig_dtype = vae.dtype
    if needs_upcast:
        vae.to(dtype=torch.float32)
        latent = latent.to(torch.float32)
    with torch.no_grad():
        image = vae.decode(latent).sample
    if needs_upcast:
        vae.to(dtype=orig_dtype)
    image = (image / 2 + 0.5).clamp(0, 1)
    image = image.cpu().permute(0, 2, 3, 1).numpy()[0]
    return Image.fromarray((image * 255).astype(np.uint8))


def save_denoise_history(denoise_history,vae,output_path):
    img_history = []
    length = len(denoise_history)
    interval = length // 10
    for i,latent in enumerate(denoise_history):
        if i%interval == 0:
            img_history.append(np.array(_latent_to_image(latent,vae)))
    img_history.append(np.array(_latent_to_image(latent,vae)))
    img_history = np.concat(img_history,axis=1)
    Image.fromarray(img_history.astype(np.uint8)).save(output_path.replace('.png','_denoise_history.png'))
    



def load_components(cfg) -> Dict[str, torch.nn.Module]:
    print(">>> 加载 SD1.5 组件...")
    kwargs = {"torch_dtype": cfg.dtype}

    vae = AutoencoderKL.from_pretrained(cfg.model_path, subfolder="vae", **kwargs)
    unet = UNet2DConditionModel.from_pretrained(cfg.model_path, subfolder="unet", **kwargs).to(cfg.device)
    text_encoder = CLIPTextModel.from_pretrained(cfg.model_path, subfolder="text_encoder", **kwargs)
    tokenizer = CLIPTokenizer.from_pretrained(cfg.model_path, subfolder="tokenizer")
    scheduler = DDIMScheduler.from_pretrained(cfg.model_path, subfolder="scheduler")

    if cfg.enable_offload and cfg.offload_vae:
        _move_module(vae, cfg.offload_device, torch.float32)
    else:
        _move_module(vae, cfg.device, _resolve_dtype(cfg.device, cfg))

    if cfg.enable_offload and cfg.offload_text_encoder:
        _move_module(text_encoder, cfg.offload_device, torch.float32)
    else:
        txt_dtype = _resolve_dtype(cfg.text_encoder_device, cfg)
        _move_module(text_encoder, cfg.text_encoder_device, txt_dtype)

    print(">>> 模型加载完成")
    return {
        "vae": vae,
        "unet": unet,
        "text_encoder": text_encoder,
        "tokenizer": tokenizer,
        "scheduler": scheduler,
    }


def encode_prompt(cfg, models: Dict[str, torch.nn.Module]) -> Tuple[torch.Tensor, torch.Tensor]:
    tokenizer = models["tokenizer"]
    text_encoder = models["text_encoder"]
    device = cfg.device
    txt_device = cfg.text_encoder_device
    txt_dtype = _resolve_dtype(txt_device, cfg)

    def _encode(text: str) -> torch.Tensor:
        tokens = tokenizer(
            text,
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            hidden = text_encoder(
                tokens.input_ids.to(txt_device),
                attention_mask=tokens.attention_mask.to(txt_device),
            )[0]
        return hidden.to(device)

    _move_module(text_encoder, txt_device, txt_dtype)
    prompt_embeds = _encode(cfg.prompt)
    if cfg.negative_prompt:
        neg_embeds = _encode(cfg.negative_prompt)
    else:
        neg_embeds = torch.zeros_like(prompt_embeds)
    if cfg.enable_offload and cfg.offload_text_encoder:
        _move_module(text_encoder, cfg.offload_device, torch.float32)
    return prompt_embeds, neg_embeds

@dataclass
class InferConfig:
    model_path: str = r"c:\Users\test\Desktop\ckpt\stable-diffusion-v1-5"
    prompt: str = "A car on the road"
    negative_prompt: str = "lowres, bad anatomy, worst quality, low quality"
    height: int = 512
    width: int = 512
    num_inference_steps: int = 50
    guidance_scale: float = 7.5
    output_path: str = "output/sd15_manual_result_inpaiting_type0.png"

    input_image_path: Optional[str] = "output/sd15_manual_result.png"
    mask_image_path: Optional[str] = "output/mask.png"

    use_inversion: bool = True 
    inversion_strength: float = 0
    use_inpainting: bool = True
    inpaiting_type: int = 0 # 0代表仅对编辑区域加噪去噪，非编辑区域始终保持清晰。1代表非编辑区域使用原图进行加噪，每步denoise后替换为对应noise level的带噪原图。

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    text_encoder_device: str = "cuda" if torch.cuda.is_available() else "cpu"

    enable_offload: bool = False
    offload_device: str = "cpu"
    offload_text_encoder: bool = True
    offload_vae: bool = True


CONFIG = InferConfig()

def manual_infer(cfg: InferConfig, models: Dict[str, torch.nn.Module]) -> Image.Image:
    prompt_embeds, neg_embeds = encode_prompt(cfg, models)

    scheduler: DDIMScheduler = models["scheduler"]
    scheduler.set_timesteps(cfg.num_inference_steps)
    timesteps = scheduler.timesteps.to(cfg.device)

    if cfg.use_inversion:
        start_idx = min(
            int(cfg.inversion_strength * (len(timesteps) - 1)),
            len(timesteps) - 1,
        )
        timesteps = timesteps[start_idx:]
        scheduler.timesteps = timesteps
        if hasattr(scheduler, "sigmas") and scheduler.sigmas is not None:
            scheduler.sigmas = scheduler.sigmas[start_idx:]

    vae = models["vae"]
    unet = models["unet"]
    _move_module(unet, cfg.device, _resolve_dtype(cfg.device, cfg))

    def _activate_vae():
        _move_module(vae, cfg.device, _resolve_dtype(cfg.device, cfg))

    def _release_vae():
        if cfg.enable_offload and cfg.offload_vae:
            _move_module(vae, cfg.offload_device, torch.float32)

    latent_shape = (1, 4, cfg.height // 8, cfg.width // 8)
    base_noise = torch.randn(latent_shape, device=cfg.device, dtype=cfg.dtype)
    mask_latent = None
    init_latent = None

    if cfg.use_inversion or cfg.use_inpainting:
        if not cfg.input_image_path:
            raise ValueError("Inversion 或 Inpainting 需要提供 input_image_path")
        init_img = _load_image(cfg.input_image_path, (cfg.width, cfg.height))
        _activate_vae()
        init_latent = _image_to_latent(init_img, vae, cfg.dtype, cfg.device)
        _release_vae()
        start_t = timesteps[0:1]
        latents = scheduler.add_noise(init_latent, base_noise, start_t)
    else:
        latents = base_noise * scheduler.init_noise_sigma

    if cfg.use_inpainting:
        if not cfg.mask_image_path:
            raise ValueError("启用 Inpainting 时必须提供 mask_image_path")
        mask = _load_mask(cfg.mask_image_path, (cfg.width, cfg.height)).to(cfg.device) # mask为1的区域代表重绘的部分，为0的区域代表固定部分
        mask_latent = _prepare_latent_mask(mask, (cfg.height // 8, cfg.width // 8)).to(cfg.dtype)
        if cfg.inpaiting_type == 0:
            a = init_latent
        elif cfg.inpaiting_type == 1:
            a = latents
        else:
            raise NotImplementedError
        latents = a * (1-mask_latent) + ( base_noise*scheduler.init_noise_sigma
        ) * (mask_latent) # 这种歌噪声初始化要求mask区域和非mask区域的noise level相同，意味着inversion的强度必须最大

    denoise_history = []
    with torch.no_grad():
        for step, t in enumerate(timesteps):
            latent_input = torch.cat([latents] * 2)
            noise_pred = unet(
                latent_input,
                t,
                encoder_hidden_states=torch.cat([neg_embeds, prompt_embeds], dim=0),
            ).sample

            noise_uncond, noise_text = noise_pred.chunk(2)
            noise_pred = noise_uncond + cfg.guidance_scale * (noise_text - noise_uncond)
            latents = scheduler.step(noise_pred, t, latents).prev_sample
            denoise_history.append(latents)

            if cfg.use_inpainting and mask_latent is not None:
                assert init_latent is not None
                if cfg.inpaiting_type == 1:
                    noised_orig = scheduler.add_noise(init_latent, base_noise, t.unsqueeze(0))
                elif cfg.inpaiting_type == 0:
                    noised_orig = init_latent
                else:
                    raise NotImplementedError
                latents = latents * mask_latent + noised_orig * (1 - mask_latent)

            if (step + 1) % max(1, len(timesteps) // 8) == 0 or step == len(timesteps) - 1:
                print(f"[DDIM] step {step + 1}/{len(timesteps)}, t={int(t)}")

    print(torch.max(latents),torch.min(latents))
    _activate_vae()
    image = _latent_to_image(latents, vae)
    save_denoise_history(denoise_history,vae,cfg.output_path)
    _release_vae()
    os.makedirs(os.path.dirname(cfg.output_path) or ".", exist_ok=True)
    image.save(cfg.output_path)
    print(f">>> 结果保存至：{cfg.output_path}")
    return image


def main() -> None:
    try:
        models = load_components(CONFIG)
        manual_infer(CONFIG, models)
        print(">>> 推理完成")
    except Exception as exc:
        print(f"推理失败：{exc}")
        raise


if __name__ == "__main__":
    main()
