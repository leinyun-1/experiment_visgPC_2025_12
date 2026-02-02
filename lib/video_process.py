import imageio
import os
from PIL import Image
import numpy as np


def turn_video_to_imgs(input_video_path, out_dir, target_frame_count=100, target_size=None):
    """
    将视频转换为图片序列
    
    Args:
        input_video_path: 输入视频路径
        out_dir: 输出目录
        target_frame_count: 预期提取的总帧数
        target_size: 目标尺寸，格式为 (width, height) 或 None（不处理）
                     如果指定，会将图片pad到该尺寸，保持原始宽高比
    """
    # 创建输出文件夹
    os.makedirs(out_dir, exist_ok=True)

    # 读取视频并获取总帧数
    reader = imageio.get_reader(input_video_path)
    total_frames = reader.count_frames()
    
    # 计算采样间隔，确保均匀采样
    if target_frame_count >= total_frames:
        # 如果目标帧数大于等于总帧数，则提取所有帧
        frame_indices = list(range(total_frames))
    else:
        # 计算采样间隔，均匀分布
        step = total_frames / target_frame_count
        frame_indices = [int(i * step) for i in range(target_frame_count)]
        # 确保最后一个索引不超过总帧数
        frame_indices = [idx for idx in frame_indices if idx < total_frames]
    
    print(f"视频总帧数: {total_frames}, 将提取 {len(frame_indices)} 帧")
    
    # 提取指定帧
    frame_set = set(frame_indices)
    saved_count = 0
    for i, frame in enumerate(reader):
        if i in frame_set:
            # 如果需要pad到目标尺寸
            if target_size is not None:
                # 将numpy数组转换为PIL Image
                if isinstance(frame, np.ndarray):
                    frame_pil = Image.fromarray(frame)
                else:
                    frame_pil = frame
                
                # Pad到目标尺寸，保持宽高比
                target_width, target_height = target_size
                original_width, original_height = frame_pil.size
                
                # 计算缩放比例，使图片能完全放入目标尺寸
                scale = min(target_width / original_width, target_height / original_height)
                new_width = int(original_width * scale)
                new_height = int(original_height * scale)
                
                # 先resize到计算出的尺寸
                frame_pil = frame_pil.resize((new_width, new_height), Image.LANCZOS)
                
                # 创建目标尺寸的黑色背景
                padded_image = Image.new('RGB', target_size, color=(0, 0, 0))
                
                # 计算居中位置
                paste_x = (target_width - new_width) // 2
                paste_y = (target_height - new_height) // 2
                
                # 将resize后的图片粘贴到中心位置
                padded_image.paste(frame_pil, (paste_x, paste_y))
                frame_pil = padded_image
                
                # 转换回numpy数组（如果需要）
                frame = np.array(frame_pil)
            
            imageio.imwrite(f'{out_dir}/frame_{saved_count:04d}.jpg', frame)
            saved_count += 1

if __name__ == "__main__":
    # target_frame_count: 预期提取的总帧数
    # target_size: (width, height)，例如 (1024, 1024) 或 (512, 512)
    # 如果指定，会将图片pad到该尺寸（保持宽高比，用黑色填充），设置为 None 则不处理
    turn_video_to_imgs('input/round_human_video.MOV', 'output/round_video', 
                       target_frame_count=100, target_size=(1024, 1024))