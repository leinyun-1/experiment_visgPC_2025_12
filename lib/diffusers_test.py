"""
基于 diffusers 的 img2img / inversion 示例脚本

功能：
- 使用 Stable Diffusion img2img pipeline（可指定 model_id，例如 sd-3）
- 支持通过 `strength`（噪声强度，0.0-1.0）控制初始噪声 level
- 支持自定义 `num_inference_steps`（推理步数）和 scheduler 类型（DDIM 或 pipeline 默认）
- 将生成结果保存到 output 目录，并打印映射到的初始 timestep

依赖（示例）：
pip install diffusers transformers accelerate safetensors torch pillow

运行示例：
python diffusers_test.py --model_id "stabilityai/stable-diffusion-3" --input input/test.png \
	--prompt "A photo of a red apple on a table" --noise_level 0.6 --num_inference_steps 50

注意：需要合适的 diffusers/transformers 版本和 GPU（如使用 float16 + cuda）。若无 GPU，可把 --device cpu
"""

import os
import argparse
from PIL import Image
import torch
from diffusers import (
	StableDiffusionImg2ImgPipeline,
	StableDiffusionPipeline,
	DDIMScheduler,
)



def load_pipeline(model_id: str, device: str, use_ddim: bool):
	"""加载 img2img pipeline 并可选替换为 DDIM 调度器以示例如何更改 schedule。"""
	# 这里不传入任何 low-level 加速参数，调用者可以根据环境自行调整（比如 torch_dtype）
	dtype = torch.float16 if (torch.cuda.is_available() and device != "cpu") else torch.float32

	print(f"Loading pipeline '{model_id}' on device={device} dtype={dtype} ...")
	pipe = StableDiffusionImg2ImgPipeline.from_pretrained(model_id, torch_dtype=dtype)

	if use_ddim:
		# 使用与原 scheduler 相同配置创建 DDIM，保留行为一致性但示例如何切换 schedule
		try:
			ddim = DDIMScheduler.from_config(pipe.scheduler.config)
			pipe.scheduler = ddim
			print("Replaced scheduler with DDIMScheduler (from_config).")
		except Exception as e:
			print("Warning: 无法替换为 DDIMScheduler，使用 pipeline 自带的 scheduler。", e)

	pipe = pipe.to(device)
	return pipe


def prepare_image(image_path: str, size: int = 512) -> Image.Image:
	img = Image.open(image_path).convert("RGB")
	# 将图片重置为方形大小（保持简洁示例）；实际使用可以选择不 resize 或按长边缩放
	img = img.resize((size, size), resample=Image.LANCZOS)
	return img


def run_img2img(
	model_id: str,
	input_image_path: str,
	prompt: str,
	output_path: str,
	noise_level: float = 0.6,
	num_inference_steps: int = 50,
	guidance_scale: float = 7.5,
	device: str = "cuda" if torch.cuda.is_available() else "cpu",
	use_ddim: bool = False,
):
	assert 0.0 <= noise_level <= 1.0, "noise_level must be between 0.0 and 1.0"

	if not os.path.exists(input_image_path):
		raise FileNotFoundError(f"Input image not found: {input_image_path}")

	pipe = load_pipeline(model_id, device, use_ddim)

	init_image = prepare_image(input_image_path)

	# img2img 的 strength 参数控制从初始噪声到干净图像反向扩散的比例。
	# Internally，pipeline 会把 strength 映射到一个初始 timestep（基于 num_inference_steps）。
	# 我们同时展示映射关系：
	total_train_timesteps = getattr(pipe.scheduler.config, "num_train_timesteps", None)
	if total_train_timesteps is not None:
		mapped_timestep = int(noise_level * (total_train_timesteps - 1))
		print(f"Scheduler total_train_timesteps={total_train_timesteps}, mapped initial timestep ~= {mapped_timestep}")
	else:
		print("无法读取 scheduler.config.num_train_timesteps，仍会使用 pipeline 的 strength 参数。")

	print(f"Running img2img with noise_level(strength)={noise_level}, num_inference_steps={num_inference_steps}, guidance_scale={guidance_scale}")

	# 执行推理
	result = pipe(
		prompt=prompt,
		init_image=init_image,
		strength=float(noise_level),
		guidance_scale=float(guidance_scale),
		num_inference_steps=int(num_inference_steps),
	)

	out_image = result.images[0]
	os.makedirs(os.path.dirname(output_path) or "./", exist_ok=True)
	out_image.save(output_path)
	print(f"Saved result to: {output_path}")
	return output_path


def run_t2i(
	model_id: str,
	prompt: str,
	output_path: str,
	height: int = 1024,
	width: int = 1024,
	num_inference_steps: int = 50,
	guidance_scale: float = 7.5,
	negative_prompt: str = None,
	device: str = "cuda" if torch.cuda.is_available() else "cpu",
	use_ddim: bool = False,
):
	"""运行 text-to-image 推理。参数说明:
	model_id: 模型ID或本地路径
	prompt: 正向提示词
	output_path: 输出图像路径
	height/width: 生成图像尺寸
	num_inference_steps: 推理步数
	guidance_scale: classifier-free guidance scale (CFG)
	negative_prompt: 负向提示词（可选）
	device: 设备 (cuda/cpu)
	use_ddim: 是否使用 DDIM scheduler
	"""
	# 加载 pipeline
	dtype = torch.float16 if (torch.cuda.is_available() and device != "cpu") else torch.float32
	print(f"Loading t2i pipeline '{model_id}' on device={device} dtype={dtype} ...")
	
	pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)

	if use_ddim:
		try:
			ddim = DDIMScheduler.from_config(pipe.scheduler.config)
			pipe.scheduler = ddim
			print("Using DDIMScheduler.")
		except Exception as e:
			print("Warning: Failed to switch to DDIMScheduler, using default scheduler.", e)

	pipe = pipe.to(device)

	# 打印推理配置
	print(f"Running t2i with:")
	print(f"  size: {width}x{height}")
	print(f"  steps: {num_inference_steps}")
	print(f"  guidance_scale: {guidance_scale}")
	if negative_prompt:
		print(f"  negative_prompt: {negative_prompt}")

	# 执行推理
	result = pipe(
		prompt=prompt,
		height=height,
		width=width,
		num_inference_steps=int(num_inference_steps),
		guidance_scale=float(guidance_scale),
		negative_prompt=negative_prompt,
	)

	# 保存结果
	out_image = result.images[0]
	os.makedirs(os.path.dirname(output_path) or "./", exist_ok=True)
	out_image.save(output_path)
	print(f"Saved result to: {output_path}")
	return output_path

def test_sdxl():
    import torch
    from diffusers import StableDiffusionXLPipeline
	

    pipe = StableDiffusionXLPipeline.from_pretrained(
        "e:/winshare_1/ckpt/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16
    )
    pipe = pipe.to("cuda")

    prompt = "a photo of an astronaut riding a horse on mars"
    image = pipe(prompt).images[0]
    image.save("output/sdxl_result.png")


if __name__ == "__main__":
    # -----------------------
    # Editor-friendly config dictionary
    # 修改下面这个 CONFIG 字典中的值来控制运行参数（无需命令行）
    # 将 USE_CONFIG 设为 True 以使用 CONFIG 中的值；设为 False 则使用命令行参数
    # -----------------------
    CONFIG = {
        # 模型和设备
        "model_id": "e:/winshare_1/ckpt/stable-diffusion-xl-base-1.0",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "use_ddim": True,  # 是否使用 DDIM scheduler

        # 基本生成参数（t2i 和 img2img 通用）
        "prompt": "A photorealistic painting of a mountain",
        "negative_prompt": None,  # 负向提示词（可选）
        "num_inference_steps": 50,
        "guidance_scale": 7.5,
        
        # img2img 专用参数
        "input_image_path": "input/test.png",  # 仅 img2img 需要
        "noise_level": 1,  # strength: 0.0 - 1.0，仅 img2img
        "image_size": 1024,  # img2img 输入图片预处理尺寸
        
        # t2i 专用参数
        "height": 1024,  # t2i 生成图片高度
        "width": 1024,   # t2i 生成图片宽度
        
        # 输出路径
        "output_path": "output/inversion_result.png",  # img2img 输出
        "t2i_output_path": "output/t2i_result.png",    # t2i 输出
    }
	# 优先使用编辑器内的 CONFIG 字典（便于调试），如果需要使用命令行则把 USE_CONFIG 设为 False
    cfg = CONFIG
	
    # out = run_img2img(
    #     model_id=cfg["model_id"],
    #     input_image_path=cfg["input_image_path"],
    #     prompt=cfg["prompt"],
    #     output_path=cfg["output_path"],
    #     noise_level=cfg.get("noise_level", 0.6),
    #     num_inference_steps=cfg.get("num_inference_steps", 50),
    #     guidance_scale=cfg.get("guidance_scale", 7.5),
    #     device=cfg.get("device", ("cuda" if torch.cuda.is_available() else "cpu")),
    #     use_ddim=cfg.get("use_ddim", False),
    # )
	
    # run_t2i(
    #     model_id=cfg["model_id"],
    #     prompt=cfg["prompt"],
    #     output_path=cfg["t2i_output_path"],
    #     height=cfg.get("height", 1024),
    #     width=cfg.get("width", 1024),
    #     num_inference_steps=cfg.get("num_inference_steps", 50),
    #     guidance_scale=cfg.get("guidance_scale", 7.5),
    #     negative_prompt=cfg.get("negative_prompt", None),
    #     device=cfg.get("device", ("cuda" if torch.cuda.is_available() else "cpu")),
    #     use_ddim=cfg.get("use_ddim", False),
    # )

    test_sdxl()
