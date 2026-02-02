import os
import numpy as np
from PIL import Image

def generate_mask(output_path='output/mask.png', size=512, center_size=256):
    """
    生成一张 size*size 的 mask，其中心部分 center_size*center_size 的区域值为 1，其余为 0。
    保存到 output_path（PNG，单通道，像素值为 0 或 1）。
    """
    dirname = os.path.dirname(output_path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)

    mask = np.zeros((size, size), dtype=np.uint8)
    start = (size - center_size) // 2
    end = start + center_size
    mask[start:end, start:end] = 255

    Image.fromarray(mask).save(output_path)

def mask_img(img_path='output/sd15_manual_result.png',mask_path='output/mask.png', out_path='output/sd15_manual_result_masked.png'):
    '''
    分别读取 mask 和 img，然后令 mask 与 img 相乘，得到 masked_img，并存储。

    参数:
      img_path: 输入 RGB 图像路径（必须）
      mask_path: 掩码图像路径（必须），支持 0/1 或 0/255 格式，单通道或三通道
      out_path: 可选，输出路径；若为 None，则使用 img 文件名加后缀 _masked.png

    返回:
      PIL.Image.Image 对象（RGB）
    '''
    if img_path is None or mask_path is None:
        raise ValueError("img_path 和 mask_path 必须提供")

    # 读取图像与掩码
    img = Image.open(img_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")  # 单通道掩码

    # 若尺寸不一致，则按最近邻插值将掩码缩放到图像大小
    if mask.size != img.size:
        mask = mask.resize(img.size, Image.NEAREST)

    img_np = np.array(img).astype(np.float32)
    mask_np = np.array(mask).astype(np.float32)

    # 掩码归一化：支持 0/1 或 0/255 两种常见表示
    maxv = mask_np.max()
    if maxv == 0:
        # 全黑掩码，直接返回全黑图
        mask_norm = np.zeros_like(mask_np, dtype=np.float32)
    elif maxv > 1:
        mask_norm = mask_np / 255.0
    else:
        mask_norm = mask_np.astype(np.float32)

    # 扩展为 H,W,1 以便广播到 RGB 通道
    mask_norm = mask_norm[..., None]

    # 按像素相乘并转换回 uint8
    masked_np = (img_np * (mask_norm)).clip(0, 255).astype(np.uint8)
    masked_img = Image.fromarray(masked_np)

    # 确定输出路径并保存
    if out_path is None:
        base, _ = os.path.splitext(img_path)
        out_path = f"{base}_masked.png"
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    masked_img.save(out_path)

    return masked_img

def turn_rgb_to_black(img_file):
    '''
    读取输入的RGB图像并改为黑白图像存储到输入位置，覆盖输入内容
    '''
    from PIL import Image
    # 打开图像
    img = Image.open(img_file).convert("RGB")
    
    # 转为灰度（黑白）
    gray_img = img.convert("L")
    
    # 保存覆盖原文件
    gray_img.save(img_file)

def mask_time_img(img_path=None,mask_path=None):
    '''
    读取输入的rgb图像和mask，将mask作用在img上，存储到输入rbg图像的路径上
    '''
    if img_path is None or mask_path is None:
        raise ValueError("img_path 和 mask_path 必须提供")

    # 复用已有逻辑，直接将结果写回原图路径
    return mask_img(img_path=img_path, mask_path=mask_path, out_path=img_path)

if __name__ == "__main__":
    #generate_mask()
    #mask_img()
    #turn_rgb_to_black('input/ifs_local_samping.png')
    mask_img(img_path='output/ifs_input/render/image/zzh_12.png',mask_path='output/ifs_input/render/mask/zzh_12_mask.png',out_path='output/ifs_input/render/image/zzh_12.png')


