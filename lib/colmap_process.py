""" 从colmap的典型输出中，选取8个均匀视角，提取相机参数为3*3内参+3*4外参，存储为[img]_intrinsic.txt和[img]_exinsic.txt
    同时将img存储到dist/img目录下，相机参数存储在dist/cam目录下。
"""




import numpy as np
import os
from pathlib import Path
import math
import shutil

def parse_images_txt(images_txt_path):
    """解析COLMAP的images.txt文件"""
    images_data = []
    
    with open(images_txt_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith('#')]
    
    i = 0
    while i < len(lines):
        # 解析图像行 (IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME)
        image_data = lines[i].split()
        if len(image_data) < 10:
            i += 1
            continue
            
        image_id = int(image_data[0])
        qw, qx, qy, qz = map(float, image_data[1:5])
        tx, ty, tz = map(float, image_data[5:8])
        camera_id = int(image_data[8])
        image_name = ' '.join(image_data[9:])
        
        # 存储图像数据
        images_data.append({
            'image_id': image_id,
            'image_name': image_name,
            'qw': qw, 'qx': qx, 'qy': qy, 'qz': qz,
            'tx': tx, 'ty': ty, 'tz': tz,
            'camera_id': camera_id
        })
        
        i += 2  # 跳过特征点行
    
    return images_data

def parse_cameras_txt(cameras_txt_path):
    """解析COLMAP的cameras.txt文件获取内参"""
    cameras = {}
    
    with open(cameras_txt_path, 'r') as f:
        for line in f:
            if line.strip() and not line.startswith('#'):
                parts = line.split()
                if len(parts) >= 4:
                    camera_id = int(parts[0])
                    camera_model = parts[1]
                    width = int(parts[2])
                    height = int(parts[3])
                    params = list(map(float, parts[4:]))
                    
                    cameras[camera_id] = {
                        'model': camera_model,
                        'width': width,
                        'height': height,
                        'params': params
                    }
    
    return cameras

def quaternion_to_rotation_matrix(qw, qx, qy, qz):
    """将四元数转换为3x3旋转矩阵"""
    # 归一化四元数
    norm = math.sqrt(qw*qw + qx*qx + qy*qy + qz*qz)
    qw, qx, qy, qz = qw/norm, qx/norm, qy/norm, qz/norm
    
    # 计算旋转矩阵
    R = np.array([
        [1 - 2*qy*qy - 2*qz*qz,     2*qx*qy - 2*qz*qw,     2*qx*qz + 2*qy*qw],
        [2*qx*qy + 2*qz*qw,         1 - 2*qx*qx - 2*qz*qz, 2*qy*qz - 2*qx*qw],
        [2*qx*qz - 2*qy*qw,         2*qy*qz + 2*qx*qw,     1 - 2*qx*qx - 2*qy*qy]
    ])
    
    return R

def get_camera_extrinsic(qw, qx, qy, qz, tx, ty, tz):
    """计算3x4外参矩阵 [R|t]"""
    # 获取旋转矩阵
    R = quaternion_to_rotation_matrix(qw, qx, qy, qz)
    
    # 平移向量
    t = np.array([[tx], [ty], [tz]])
    
    # 外参矩阵 [R|t]
    extrinsic = np.hstack([R, t])
    
    return extrinsic

def get_camera_intrinsic(camera_data, default_focal_length=1000):
    """从相机数据生成3x3内参矩阵"""
    if not camera_data:
        # 默认内参（如果找不到对应的相机数据）
        return np.array([
            [default_focal_length, 0, 960],
            [0, default_focal_length, 540],
            [0, 0, 1]
        ])
    
    model = camera_data['model']
    params = camera_data['params']
    width = camera_data['width']
    height = camera_data['height']
    
    if model == 'SIMPLE_PINHOLE':
        # 参数: [f, cx, cy]
        f, cx, cy = params
        K = np.array([
            [f, 0, cx],
            [0, f, cy],
            [0, 0, 1]
        ])
    elif model == 'PINHOLE':
        # 参数: [fx, fy, cx, cy]
        fx, fy, cx, cy = params
        K = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ])
    elif model == 'SIMPLE_RADIAL':
        # 参数: [f, cx, cy, k]
        f, cx, cy, k = params
        K = np.array([
            [f, 0, cx],
            [0, f, cy],
            [0, 0, 1]
        ])
    else:
        # 通用处理：使用第一个参数作为焦距
        f = params[0] if params else default_focal_length
        K = np.array([
            [f, 0, width/2],
            [0, f, height/2],
            [0, 0, 1]
        ])
    
    return K

def select_uniform_views(images_data, num_views=8):
    """从图像数据中选择尽可能均匀分布的视角（按索引均匀采样）"""
    if len(images_data) <= num_views:
        return images_data
    
    # 计算均匀间隔，确保所有间隔（包括首尾）尽可能相等
    total_images = len(images_data)
    if num_views == 1:
        selected_indices = [0]
    else:
        # 计算精确的间隔
        # 总长度是从第一个(0)到最后一个(total_images-1)的距离
        # 有 num_views-1 个间隔
        step = (total_images - 1) / (num_views - 1)
        # 生成均匀分布的索引
        selected_indices = []
        for i in range(num_views):
            idx = round(i * step)
            # 确保索引在有效范围内
            idx = max(0, min(idx, total_images - 1))
            selected_indices.append(idx)
        # 强制第一个和最后一个
        selected_indices[0] = 0
        selected_indices[-1] = total_images - 1
    
    # 去重并保持顺序
    selected_indices = sorted(list(dict.fromkeys(selected_indices)))
    
    selected_views = [images_data[i] for i in selected_indices]
    return selected_views

def save_matrix_to_file(matrix, filename, header=""):
    """将矩阵保存到文本文件"""
    with open(filename, 'w',encoding='utf-8') as f:
        if header:
            f.write(header + '\n')
        for row in matrix:
            f.write(' '.join(f'{x:.8f}' for x in row) + '\n')

def process_colmap_views(project_dir, output_dir, num_views=8):
    """主处理函数：从COLMAP项目提取均匀视角的相机参数"""
    project_path = Path(project_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 文件路径
    images_txt_path = project_path / "images.txt"
    cameras_txt_path = project_path / "cameras.txt"
    
    if not images_txt_path.exists():
        # 尝试在sparse/0/目录下查找
        images_txt_path = project_path / "sparse" / "0" / "images.txt"
        cameras_txt_path = project_path / "sparse" / "0" / "cameras.txt"
    
    if not images_txt_path.exists():
        raise FileNotFoundError(f"找不到images.txt文件: {images_txt_path}")
    
    print(f"解析文件: {images_txt_path}")
    
    # 解析数据
    images_data = parse_images_txt(images_txt_path)
    print(f"找到 {len(images_data)} 个已注册的相机")
    
    if len(images_data) == 0:
        raise ValueError("没有找到有效的相机数据")
    
    # 解析相机内参
    if cameras_txt_path.exists():
        cameras_data = parse_cameras_txt(cameras_txt_path)
        print(f"找到 {len(cameras_data)} 个相机内参配置")
    else:
        cameras_data = {}
        print("警告: 未找到cameras.txt，将使用默认内参")
    
    # 选择均匀分布的视角
    selected_views = select_uniform_views(images_data, num_views)
    print(f"选择了 {len(selected_views)} 个均匀分布的视角")
    
    # 为每个选择的视角生成参数文件
    for i, view_data in enumerate(selected_views):
        image_name = Path(view_data['image_name']).stem  # 去除扩展名
        camera_id = view_data['camera_id']
        
        # 获取相机内参
        camera_info = cameras_data.get(camera_id, {})
        intrinsic = get_camera_intrinsic(camera_info)
        
        # 计算外参
        extrinsic = get_camera_extrinsic(
            view_data['qw'], view_data['qx'], view_data['qy'], view_data['qz'],
            view_data['tx'], view_data['ty'], view_data['tz']
        )
        
        # 生成输出文件名
        intrinsic_file = output_path / f"{image_name}_intrinsic.txt"
        extrinsic_file = output_path / f"{image_name}_extrinsic.txt"
        
        # 保存矩阵
        save_matrix_to_file(intrinsic, intrinsic_file, 
                           f"# 内参矩阵 K (3x3) for {view_data['image_name']}")
        save_matrix_to_file(extrinsic, extrinsic_file, 
                           f"# 外参矩阵 [R|t] (3x4) for {view_data['image_name']}")
        
        print(f"生成: {intrinsic_file.name}, {extrinsic_file.name}")
    
    # 生成汇总信息文件
    summary_file = output_path / "camera_parameters_summary.txt"
    with open(summary_file, 'w',encoding='utf-8') as f:
        f.write("# 相机参数汇总\n")
        f.write(f"总图像数: {len(images_data)}\n")
        f.write(f"选择的视角数: {len(selected_views)}\n")
        f.write(f"输出目录: {output_path}\n\n")
        
        f.write("选择的视角列表:\n")
        for i, view_data in enumerate(selected_views):
            f.write(f"{i+1:2d}. {view_data['image_name']}\n")
    
    print(f"\n处理完成! 共生成 {len(selected_views) * 2} 个参数文件")
    print(f"汇总文件: {summary_file.name}")
    
    return selected_views

def main():

    # 配置参数
    COLMAP_PROJECT_DIR = "output/colmap_proj_round_video/sparse/0"  # COLMAP项目目录（包含images.txt和cameras.txt）
    OUTPUT_DIR = "output/ifs_input/"  # 输出目录
    NUM_VIEWS = 8  # 要提取的视角数量
    
    # try:
    selected_views = process_colmap_views(COLMAP_PROJECT_DIR, OUTPUT_DIR+'cam', NUM_VIEWS)
    
    # 打印选择的图像列表
    print("\n选择的图像:")
    for i, view in enumerate(selected_views):
        print(f"  {i+1}: {view['image_name']}")
        shutil.copy('output/colmap_proj_round_video/images/'+view['image_name'],OUTPUT_DIR+'img/'+view['image_name'])
            
    # except Exception as e:
    #     print(f"错误: {e}")
    #     print("\n使用说明:")
    #     print("1. 确保COLMAP项目目录包含images.txt和cameras.txt")
    #     print("2. 常见的目录结构:")
    #     print("   - ./sparse/0/images.txt")
    #     print("   - ./sparse/0/cameras.txt")
    #     print("3. 可以修改脚本开头的路径配置")

if __name__ == "__main__":
    main()