"""
SDXL 手动推理脚本
需求：
1. 使用本地 SDXL 模型（路径：c:\\Users\\test\\Desktop\\ckpt\\stable-diffusion-xl-base-1.0）
2. 使用 DDIM 调度器并支持 inversion（可从任意 timestep 开始，支持“非 1000 → 0” 的反向时间）
3. 使用 for 循环配合 VAE/UNet 等底层 API，禁止直接使用 pipeline
4. Inpainting：每次去噪后，将非 mask 区域替换为对应噪声等级的原图区域，可通过开关启用
5. Inversion：可选从带噪图像开始推理
"""

import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer, AutoTokenizer


# ==================== 配置 ====================
@dataclass
class InferConfig:
    model_path: str = r"c:\Users\test\Desktop\ckpt\stable-diffusion-xl-base-1.0"
    #prompt: str = "a red modern car on the road, photorealistic, realistic, photography, high quality, detailed"
    prompt: str = "a chinese woman with long hair and yellow hairband"
    negative_prompt: str = (
        "cartoon, anime, illustration, drawing, painting, sketch, artwork, "
        "comic, manga, stylized, artistic, lowres, bad anatomy, worst quality, "
        "low quality, jpeg artifacts, watermark, 3d render, cgi"
    )
    height: int = 1024
    width: int = 1024
    num_inference_steps: int = 50
    guidance_scale: float = 9.0  # 提高以增强提示词控制，推荐 7.5-12.0
    output_path: str = "output/sdxl_dql.png"

    # 输入图像 / Mask（img2img 或 inpainting 用）
    input_image_path: Optional[str] = "input/dql.png"
    mask_image_path: Optional[str] = None

    # 功能开关
    use_inversion: bool = False
    inversion_strength: float = 0.3  # 0~1，越小初始噪声越多
    use_inpainting: bool = False

    # 设备
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    text_encoder_device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # 组件 offload
    enable_offload: bool = True
    offload_device: str = "cpu"
    offload_text_encoder: bool = True
    offload_vae: bool = False


CONFIG = InferConfig()


def _resolve_dtype(device: str, cfg: InferConfig) -> torch.dtype:
    """
    根据设备类型解析合适的数据类型。

    Args:
        device: str - 设备字符串，如 "cuda" 或 "cpu"
        cfg: InferConfig - 推理配置对象

    Returns:
        torch.dtype - 数据类型，CUDA设备返回cfg.dtype，CPU返回torch.float32
    """
    torch_device = torch.device(device)
    return cfg.dtype if torch_device.type == "cuda" else torch.float32


def _move_module(module: torch.nn.Module, device: str, dtype: torch.dtype) -> None:
    """
    将PyTorch模块移动到指定设备和数据类型。

    Args:
        module: torch.nn.Module - 要移动的PyTorch模块（可为None）
        device: str - 目标设备字符串，如 "cuda:0" 或 "cpu"
        dtype: torch.dtype - 目标数据类型，如 torch.float16 或 torch.float32

    Returns:
        None - 原地修改模块，无返回值
    """
    if module is None:
        return
    module.to(device=torch.device(device), dtype=dtype)


def _vae_scaling_factor(vae: AutoencoderKL) -> float:
    """
    获取VAE的缩放因子，用于latent空间的编码/解码。

    Args:
        vae: AutoencoderKL - VAE模型对象

    Returns:
        float - VAE缩放因子，SDXL通常为0.13025，SD1.x为0.18215
    """
    return float(getattr(getattr(vae, "config", None), "scaling_factor", 0.13025))  # 之前系数用的0.18215，导致vae解码后为nan。


# ==================== 工具函数 ====================
def _load_image(path: str, size: Tuple[int, int]) -> Image.Image:
    """
    加载并调整图像大小。

    Args:
        path: str - 图像文件路径
        size: Tuple[int, int] - 目标尺寸 (width, height)

    Returns:
        Image.Image - PIL图像对象，RGB模式，尺寸为size
    """
    img = Image.open(path).convert("RGB")
    return img.resize(size, Image.LANCZOS)


def _load_mask(path: str, size: Tuple[int, int]) -> torch.Tensor:
    """
    加载mask图像并转换为二值张量。

    Args:
        path: str - mask图像文件路径
        size: Tuple[int, int] - 目标尺寸 (width, height)

    Returns:
        torch.Tensor - 形状为 [H, W] 的float32张量，值域[0,1]
                      1表示需要再生成的区域，0表示保留原图区域
    """
    mask = Image.open(path).convert("L")
    mask = mask.resize(size, Image.NEAREST)
    mask = torch.from_numpy(np.array(mask)).float() / 255.0
    return (mask > 0.5).float()


def _prepare_latent_mask(mask: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
    """
    将mask下采样到latent空间尺寸。

    Args:
        mask: torch.Tensor - 形状为 [H, W] 的mask张量，值域[0,1]
        target_hw: Tuple[int, int] - latent空间的目标尺寸 (height, width)，通常为 (H//8, W//8)

    Returns:
        torch.Tensor - 形状为 [1, 1, H', W'] 的mask张量，值域[0,1]
                      其中 H'=target_hw[0], W'=target_hw[1]
    """
    mask = F.interpolate(
        mask.unsqueeze(0).unsqueeze(0),
        size=target_hw,
        mode="nearest",
    )
    return mask


def _image_to_latent(image: Image.Image, vae: AutoencoderKL, dtype: torch.dtype, device: str) -> torch.Tensor:
    """
    将PIL图像编码为VAE latent空间表示。

    Args:
        image: Image.Image - PIL图像对象，RGB模式，任意尺寸
        vae: AutoencoderKL - VAE编码器模型
        dtype: torch.dtype - 目标数据类型，如torch.float16或torch.float32
        device: str - 目标设备，如"cuda:0"或"cpu"

    Returns:
        torch.Tensor - 形状为 [1, 4, H//8, W//8] 的latent张量
                      值域取决于VAE缩放因子，已应用scaling_factor缩放
                      数据类型为dtype，位于device上
    """
    arr = np.array(image).astype(np.float32) / 127.5 - 1.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device)
    scale = _vae_scaling_factor(vae)
    
    # VAE编码需要float32精度，否则可能产生NaN
    vae_dtype_original = next(vae.parameters()).dtype
    vae.to(torch.float32)
    tensor = tensor.to(torch.float32)
    
    with torch.no_grad():
        latent = vae.encode(tensor).latent_dist.sample() * scale
    
    # 恢复VAE的原始dtype
    vae.to(vae_dtype_original)
    # 将latent转换为目标dtype
    latent = latent.to(dtype)
    
    return latent


def _latent_to_image(latent: torch.Tensor, vae: AutoencoderKL) -> Image.Image:
    """
    将VAE latent解码为PIL图像。

    Args:
        latent: torch.Tensor - 形状为 [1, 4, H, W] 的latent张量
                值域取决于VAE缩放因子，需要先除以scaling_factor
        vae: AutoencoderKL - VAE解码器模型

    Returns:
        Image.Image - PIL图像对象，RGB模式，尺寸为 [H*8, W*8]
                     像素值范围[0, 255]，uint8类型
    """
    scale = _vae_scaling_factor(vae)
    latent = latent / scale
    vae.to(torch.float32)
    with torch.no_grad():
        image = vae.decode(latent.to(torch.float32), return_dict=False)[0]
    print(torch.max(image), torch.min(image))
    image = (image / 2 + 0.5).clamp(0, 1)
    image = image.cpu().permute(0, 2, 3, 1).numpy()[0]
    return Image.fromarray((image * 255).astype(np.uint8))


# ==================== 模型加载 ====================
def load_components(cfg: InferConfig) -> Dict[str, torch.nn.Module]:
    """
    加载SDXL模型的所有组件（VAE、UNet、Text Encoder、Tokenizer、Scheduler）。

    Args:
        cfg: InferConfig - 推理配置对象，包含模型路径、设备、数据类型等

    Returns:
        Dict[str, torch.nn.Module] - 包含以下键的字典：
            "vae": AutoencoderKL - VAE模型，根据offload配置可能位于CPU或GPU
            "unet": UNet2DConditionModel - UNet模型，位于cfg.device
            "text_encoder": CLIPTextModel - 第一个文本编码器，根据offload配置可能位于CPU或GPU
            "text_encoder_2": CLIPTextModel - 第二个文本编码器，根据offload配置可能位于CPU或GPU
            "tokenizer": CLIPTokenizer - 第一个tokenizer（无设备概念）
            "tokenizer_2": AutoTokenizer - 第二个tokenizer（无设备概念）
            "scheduler": DDIMScheduler - DDIM调度器（无设备概念）
    """
    print(">>> 加载 SDXL 组件...")
    kwargs = {"torch_dtype": cfg.dtype}

    vae = AutoencoderKL.from_pretrained(cfg.model_path, subfolder="vae", **kwargs)
    unet = UNet2DConditionModel.from_pretrained(cfg.model_path, subfolder="unet", **kwargs).to(
        cfg.device
    )
    text_encoder = CLIPTextModel.from_pretrained(cfg.model_path, subfolder="text_encoder", **kwargs)
    text_encoder_2 = CLIPTextModel.from_pretrained(cfg.model_path, subfolder="text_encoder_2", **kwargs)
    tokenizer = CLIPTokenizer.from_pretrained(cfg.model_path, subfolder="tokenizer")
    tokenizer_2 = AutoTokenizer.from_pretrained(cfg.model_path, subfolder="tokenizer_2")
    scheduler = DDIMScheduler.from_pretrained(cfg.model_path, subfolder="scheduler")

    if cfg.enable_offload and cfg.offload_vae:
        _move_module(vae, cfg.offload_device, torch.float32)
    else:
        _move_module(vae, cfg.device, _resolve_dtype(cfg.device, cfg))

    if cfg.enable_offload and cfg.offload_text_encoder:
        _move_module(text_encoder, cfg.offload_device, torch.float32)
        _move_module(text_encoder_2, cfg.offload_device, torch.float32)
    else:
        txt_dtype = _resolve_dtype(cfg.text_encoder_device, cfg)
        _move_module(text_encoder, cfg.text_encoder_device, txt_dtype)
        _move_module(text_encoder_2, cfg.text_encoder_device, txt_dtype)

    print(">>> 模型加载完成")
    return {
        "vae": vae,
        "unet": unet,
        "text_encoder": text_encoder,
        "text_encoder_2": text_encoder_2,
        "tokenizer": tokenizer,
        "tokenizer_2": tokenizer_2,
        "scheduler": scheduler,
    }


# ==================== 文本编码 ====================
def encode_prompts(
    cfg: InferConfig, models: Dict[str, torch.nn.Module]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    编码正向和负向提示词为文本嵌入向量。

    Args:
        cfg: InferConfig - 推理配置对象，包含prompt、negative_prompt等
        models: Dict[str, torch.nn.Module] - 模型字典，需包含tokenizer、tokenizer_2、
                text_encoder、text_encoder_2

    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] - 四个张量的元组：
            prompt_embeds: torch.Tensor - 形状为 [1, 77, 2048] 的正向提示词嵌入
                          由两个text encoder的倒数第二层hidden states在特征维度拼接
                          数据类型为cfg.dtype，位于cfg.device
            neg_embeds: torch.Tensor - 形状为 [1, 77, 2048] 的负向提示词嵌入
                       格式同prompt_embeds，如果negative_prompt为空则为全零张量
            pooled: torch.Tensor - 形状为 [1, hidden_dim] 的正向pooled嵌入
                   来自text_encoder_2的text_embeds或pooler_output
                   数据类型为cfg.dtype，位于cfg.device
            neg_pooled: torch.Tensor - 形状为 [1, hidden_dim] 的负向pooled嵌入
                       格式同pooled，如果negative_prompt为空则为全零张量
    """
    tokenizer = models["tokenizer"]
    tokenizer_2 = models["tokenizer_2"]
    text_encoder = models["text_encoder"]
    text_encoder_2 = models["text_encoder_2"]
    device = cfg.device
    txt_device = cfg.text_encoder_device
    txt_dtype = _resolve_dtype(txt_device, cfg)

    def _encode(text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        内部函数：编码单个文本字符串。

        Args:
            text: str - 要编码的文本字符串

        Returns:
            Tuple[torch.Tensor, torch.Tensor] - (prompt_embeds, pooled)
                prompt_embeds: [1, 77, 2048] - 拼接后的文本嵌入
                pooled: [1, hidden_dim] - pooled嵌入
        """
        tokens = tokenizer(
            text,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        )
        tokens_2 = tokenizer_2(
            text,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            clip_hidden = text_encoder(
                tokens.input_ids.to(txt_device), output_hidden_states=True
            ).hidden_states[-2]

            clip_outputs_2 = text_encoder_2(
                tokens_2.input_ids.to(txt_device), output_hidden_states=True, return_dict=True
            )
            clip_hidden_2 = clip_outputs_2.hidden_states[-2]

            if hasattr(clip_outputs_2, "text_embeds") and clip_outputs_2.text_embeds is not None:
                pooled = clip_outputs_2.text_embeds
            elif hasattr(clip_outputs_2, "pooler_output") and clip_outputs_2.pooler_output is not None:
                pooled = clip_outputs_2.pooler_output
            else:
                raise ValueError("text_encoder_2 输出格式不正确")

        return (
            torch.cat([clip_hidden, clip_hidden_2], dim=-1).to(device),
            pooled.to(device),
        )

    _move_module(text_encoder, txt_device, txt_dtype)
    _move_module(text_encoder_2, txt_device, txt_dtype)

    prompt_embeds, pooled = _encode(cfg.prompt)
    if cfg.negative_prompt:
        neg_embeds, neg_pooled = _encode(cfg.negative_prompt)
    else:
        neg_embeds = torch.zeros_like(prompt_embeds)
        neg_pooled = torch.zeros_like(pooled)

    if cfg.enable_offload and cfg.offload_text_encoder:
        _move_module(text_encoder, cfg.offload_device, torch.float32)
        _move_module(text_encoder_2, cfg.offload_device, torch.float32)

    return prompt_embeds, neg_embeds, pooled, neg_pooled


# ==================== 推理逻辑 ====================
def manual_infer(cfg: InferConfig, models: Dict[str, torch.nn.Module]) -> Image.Image:
    """
    执行SDXL手动推理流程，支持text-to-image、img2img、inpainting和inversion模式。

    Args:
        cfg: InferConfig - 推理配置对象，包含：
            - prompt/negative_prompt: 提示词
            - height/width: 输出图像尺寸（通常为1024x1024）
            - num_inference_steps: DDIM推理步数（如40）
            - guidance_scale: CFG引导强度（如7.0）
            - use_inversion: 是否启用inversion模式（从带噪图像开始）
            - use_inpainting: 是否启用inpainting模式
            - input_image_path: 输入图像路径（inversion/inpainting需要）
            - mask_image_path: mask图像路径（inpainting需要）
            - device/dtype: 推理设备和数据类型
        models: Dict[str, torch.nn.Module] - 模型字典，需包含所有SDXL组件

    Returns:
        Image.Image - 生成的PIL图像对象，RGB模式，尺寸为[cfg.height, cfg.width]
                     已保存到cfg.output_path

    内部流程：
        1. 编码文本提示词为嵌入向量
        2. 初始化scheduler和timesteps（支持inversion截取）
        3. 初始化latents：
           - text2img: 纯噪声 * init_noise_sigma
           - img2img/inversion: 原图编码后加噪
           - inpainting: mask区域用噪声，非mask区域用原图加噪
        4. DDIM去噪循环（num_inference_steps步）：
           - 每步UNet预测噪声（CFG）
           - scheduler.step去噪
           - inpainting模式下混合mask区域
        5. VAE解码latent为图像并保存
    """
    prompt_embeds, neg_embeds, pooled, neg_pooled = encode_prompts(cfg, models)

    scheduler: DDIMScheduler = models["scheduler"]
    scheduler.set_timesteps(cfg.num_inference_steps)
    timesteps = scheduler.timesteps.to(cfg.device)

    # 允许 inversion：选择 timesteps 子序列
    if cfg.use_inversion:
        start_idx = min(
            int(cfg.inversion_strength * (len(timesteps) - 1)),
            len(timesteps) - 1,
        )
        timesteps = timesteps[start_idx:]
        scheduler.timesteps = timesteps
        if hasattr(scheduler, "sigmas") and scheduler.sigmas is not None:
            scheduler.sigmas = scheduler.sigmas[start_idx:]

    latent_shape = (1, 4, cfg.height // 8, cfg.width // 8)
    vae = models["vae"]
    unet = models["unet"]
    _move_module(unet, cfg.device, _resolve_dtype(cfg.device, cfg))

    def _activate_vae():
        _move_module(vae, cfg.device, _resolve_dtype(cfg.device, cfg))

    def _release_vae():
        if cfg.enable_offload and cfg.offload_vae:
            _move_module(vae, cfg.offload_device, torch.float32)

    latents: torch.Tensor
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
        mask = _load_mask(cfg.mask_image_path, (cfg.width, cfg.height)).to(cfg.device)
        mask_latent = _prepare_latent_mask(
            mask,
            (cfg.height // 8, cfg.width // 8),
        )
        # 初始 latent：mask=1 区域来自噪声，其他区域保持原图噪声
        latents = latents * mask_latent + scheduler.add_noise(
            init_latent, base_noise, timesteps[0:1]
        ) * (1 - mask_latent)

    add_text_embeds = torch.cat([neg_pooled, pooled], dim=0)
    base_add_time = torch.tensor(
        [[cfg.height, cfg.width, 0, 0, cfg.height, cfg.width]],
        device=cfg.device,
        dtype=prompt_embeds.dtype,
    )
    add_time_ids = torch.cat([base_add_time, base_add_time], dim=0)

    with torch.no_grad():
        for step, t in enumerate(timesteps):
            latent_input = torch.cat([latents] * 2)
            latent_input = scheduler.scale_model_input(latent_input, t)
            noise_pred = unet(
                latent_input,
                t,
                encoder_hidden_states=torch.cat([neg_embeds, prompt_embeds], dim=0),
                added_cond_kwargs={"text_embeds": add_text_embeds, "time_ids": add_time_ids},
                return_dict=False,
            )[0]

            noise_uncond, noise_text = noise_pred.chunk(2)
            noise_pred = noise_uncond + cfg.guidance_scale * (noise_text - noise_uncond)
            latents = scheduler.step(noise_pred, t, latents).prev_sample

            if cfg.use_inpainting and mask_latent is not None:
                assert init_latent is not None
                noised_orig = scheduler.add_noise(init_latent, base_noise, t.unsqueeze(0))
                latents = latents * mask_latent + noised_orig * (1 - mask_latent)

            if (step + 1) % max(1, len(timesteps) // 8) == 0 or step == len(timesteps) - 1:
                print(f"[DDIM] step {step + 1}/{len(timesteps)}, t={int(t)}")

    print(torch.max(latents), torch.min(latents))
    _activate_vae()
    image = _latent_to_image(latents, vae)
    _release_vae()
    os.makedirs(os.path.dirname(cfg.output_path) or ".", exist_ok=True)
    #image.save(cfg.output_path)
    print(f">>> 结果保存至：{cfg.output_path}")
    return image


def multi_start_to_x0_exp():
    '''
    阅读本文件其他代码，搞清楚sdxl的正常推理方式。
    读取一张图片作为x0，加入10种不同noise level的噪声，得到长度为10的[xt]列表
    然后分别从每个xt直接一步denoise预测x0，由于ddpm预测的是epsilon也就是噪声，因此需要结合输入xt和预测噪声来计算x0
    最终得到10个x0，将预测的10个x0进行decode后，拼接成一整个图像存储。
    '''
    cfg = CONFIG
    models = load_components(cfg)
    prompt_embeds, neg_embeds, pooled, neg_pooled = encode_prompts(cfg, models)

    scheduler: DDIMScheduler = models["scheduler"]
    scheduler.set_timesteps(cfg.num_inference_steps)
    timesteps = scheduler.timesteps.to(cfg.device)

    # 均匀选取10个 timestep 作为不同的 noise level
    if len(timesteps) >= 10:
        idx = torch.linspace(0, len(timesteps) - 1, steps=10).round().long()
    else:
        idx = torch.arange(len(timesteps))
    chosen_ts = timesteps[idx]

    vae = models["vae"]
    unet = models["unet"]
    _move_module(unet, cfg.device, _resolve_dtype(cfg.device, cfg))

    def _activate_vae():
        _move_module(vae, cfg.device, _resolve_dtype(cfg.device, cfg))

    def _release_vae():
        if cfg.enable_offload and cfg.offload_vae:
            _move_module(vae, cfg.offload_device, torch.float32)

    if not cfg.input_image_path:
        raise ValueError("multi_start_to_x0_exp 需要提供 input_image_path 作为 x0")
    init_img = _load_image(cfg.input_image_path, (cfg.width, cfg.height))
    _activate_vae()
    x0_latent = _image_to_latent(init_img, vae, cfg.dtype, cfg.device)
    _release_vae()

    base_noise = torch.randn_like(x0_latent)

    add_text_embeds = torch.cat([neg_pooled, pooled], dim=0)
    base_add_time = torch.tensor(
        [[cfg.height, cfg.width, 0, 0, cfg.height, cfg.width]],
        device=cfg.device,
        dtype=prompt_embeds.dtype,
    )
    add_time_ids = torch.cat([base_add_time, base_add_time], dim=0)

    pred_x0_list = []
    with torch.no_grad():
        for t in chosen_ts:
            t_batch = t.unsqueeze(0)
            xt = scheduler.add_noise(x0_latent, base_noise, t_batch)

            latent_input = torch.cat([xt] * 2)
            latent_input = scheduler.scale_model_input(latent_input, t)

            noise_pred = unet(
                latent_input,
                t,
                encoder_hidden_states=torch.cat([neg_embeds, prompt_embeds], dim=0),
                added_cond_kwargs={"text_embeds": add_text_embeds, "time_ids": add_time_ids},
                return_dict=False,
            )[0]

            noise_uncond, noise_text = noise_pred.chunk(2)
            noise_pred = noise_uncond + cfg.guidance_scale * (noise_text - noise_uncond)

            step_out = scheduler.step(noise_pred, t, xt, return_dict=True)
            if hasattr(step_out, "pred_original_sample") and step_out.pred_original_sample is not None:
                pred_x0 = step_out.pred_original_sample
            else:
                t_idx = (timesteps == t).nonzero(as_tuple=False)
                if t_idx.numel() == 0:
                    raise RuntimeError("无法找到对应 timestep 以手动计算 x0")
                alpha_prod = scheduler.alphas_cumprod[t_idx.item()]
                alpha = torch.sqrt(alpha_prod)
                sigma = torch.sqrt(1 - alpha_prod)
                pred_x0 = (xt - sigma * noise_pred) / alpha

            pred_x0_list.append(pred_x0)

    _activate_vae()
    decoded_imgs = [_latent_to_image(lat, vae) for lat in pred_x0_list]
    _release_vae()

    concat = np.concatenate([np.array(img) for img in decoded_imgs], axis=1)
    out_path = cfg.output_path.replace(".png", "_multi_start.png")
    Image.fromarray(concat.astype(np.uint8)).save(out_path)
    print(f"[multi_start_to_x0_exp] 结果已保存：{out_path}")

def multi_start_to_x0_exp_1():
    '''
    阅读本文件其他代码，搞清楚sdxl的正常推理方式。阅读命名相近的函数multi_start_to_x0_exp()，它的xt来自于真实x0加噪.
    现在我需要模型从pure noise xT 开始denoise，在过程中得到10个不同noise level的xt
    然后分别从每个xt直接一步denoise预测x0，由于ddpm预测的是epsilon也就是噪声，因此需要结合输入xt和预测噪声来计算x0
    最终得到10个x0，将预测的10个x0进行decode后，拼接成一整个图像存储。
    '''
    
    cfg = CONFIG
    models = load_components(cfg)
    prompt_embeds, neg_embeds, pooled, neg_pooled = encode_prompts(cfg, models)

    scheduler: DDIMScheduler = models["scheduler"]
    scheduler.set_timesteps(cfg.num_inference_steps)
    timesteps = scheduler.timesteps.to(cfg.device)

    vae = models["vae"]
    unet = models["unet"]
    _move_module(unet, cfg.device, _resolve_dtype(cfg.device, cfg))

    def _activate_vae():
        _move_module(vae, cfg.device, _resolve_dtype(cfg.device, cfg))

    def _release_vae():
        if cfg.enable_offload and cfg.offload_vae:
            _move_module(vae, cfg.offload_device, torch.float32)

    latent_shape = (1, 4, cfg.height // 8, cfg.width // 8)
    latents = torch.randn(latent_shape, device=cfg.device, dtype=cfg.dtype) * scheduler.init_noise_sigma

    add_text_embeds = torch.cat([neg_pooled, pooled], dim=0)
    base_add_time = torch.tensor(
        [[cfg.height, cfg.width, 0, 0, cfg.height, cfg.width]],
        device=cfg.device,
        dtype=prompt_embeds.dtype,
    )
    add_time_ids = torch.cat([base_add_time, base_add_time], dim=0)

    xt_trace = []
    with torch.no_grad():
        for t in timesteps:
            xt_trace.append((latents.clone(), t))

            latent_input = torch.cat([latents] * 2)
            latent_input = scheduler.scale_model_input(latent_input, t)
            noise_pred = unet(
                latent_input,
                t,
                encoder_hidden_states=torch.cat([neg_embeds, prompt_embeds], dim=0),
                added_cond_kwargs={"text_embeds": add_text_embeds, "time_ids": add_time_ids},
                return_dict=False,
            )[0]

            noise_uncond, noise_text = noise_pred.chunk(2)
            noise_pred = noise_uncond + cfg.guidance_scale * (noise_text - noise_uncond)
            latents = scheduler.step(noise_pred, t, latents).prev_sample

    if len(xt_trace) >= 10:
        idx = torch.linspace(0, len(xt_trace) - 1, steps=10).round().long().tolist()
    else:
        idx = list(range(len(xt_trace)))
    chosen_xt = [xt_trace[i] for i in idx]

    pred_x0_list = []
    with torch.no_grad():
        for xt, t in chosen_xt:
            latent_input = torch.cat([xt] * 2)
            latent_input = scheduler.scale_model_input(latent_input, t)
            noise_pred = unet(
                latent_input,
                t,
                encoder_hidden_states=torch.cat([neg_embeds, prompt_embeds], dim=0),
                added_cond_kwargs={"text_embeds": add_text_embeds, "time_ids": add_time_ids},
                return_dict=False,
            )[0]

            noise_uncond, noise_text = noise_pred.chunk(2)
            noise_pred = noise_uncond + cfg.guidance_scale * (noise_text - noise_uncond)

            step_out = scheduler.step(noise_pred, t, xt, return_dict=True)
            if hasattr(step_out, "pred_original_sample") and step_out.pred_original_sample is not None:
                pred_x0 = step_out.pred_original_sample
            else:
                t_idx = (timesteps == t).nonzero(as_tuple=False)
                if t_idx.numel() == 0:
                    raise RuntimeError("无法找到对应 timestep 以手动计算 x0")
                alpha_prod = scheduler.alphas_cumprod[t_idx.item()]
                alpha = torch.sqrt(alpha_prod)
                sigma = torch.sqrt(1 - alpha_prod)
                pred_x0 = (xt - sigma * noise_pred) / alpha

            pred_x0_list.append(pred_x0)

    _activate_vae()
    xt_imgs = [_latent_to_image(pair[0], vae) for pair in chosen_xt]
    decoded_imgs = [_latent_to_image(lat, vae) for lat in pred_x0_list]
    _release_vae()

    row_xt = np.concatenate([np.array(img) for img in xt_imgs], axis=1)
    row_x0 = np.concatenate([np.array(img) for img in decoded_imgs], axis=1)
    concat = np.concatenate([row_xt, row_x0], axis=0)
    out_path = cfg.output_path.replace(".png", "_multi_start_1.png")
    Image.fromarray(concat.astype(np.uint8)).save(out_path)
    print(f"[multi_start_to_x0_exp_1] 结果已保存：{out_path}")

def main() -> None:
    """
    主函数：加载模型并执行推理。

    Args:
        无 - 使用全局CONFIG配置对象

    Returns:
        None - 无返回值，结果图像保存到CONFIG.output_path

    Raises:
        Exception - 如果模型加载或推理过程中出现任何错误，会打印错误信息并重新抛出
    """
    try:
        models = load_components(CONFIG)
        inversion_strengths = [0,0.1,0.2,0.3,0.4,0.5,0.6]
        result_imgs = []
        outpath = CONFIG.output_path
        for i in inversion_strengths:
            CONFIG.inversion_strength = i
            result_imgs.append(np.array(manual_infer(CONFIG, models)))
        result_img_all = np.concat(result_imgs,axis=1)
        Image.fromarray(result_img_all.astype(np.uint8)).save(outpath)
        print(">>> 推理完成")
    except Exception as exc:
        print(f"推理失败：{exc}")
        raise

if __name__ == "__main__":
    #main()
    #multi_start_to_x0_exp()
    multi_start_to_x0_exp_1()

