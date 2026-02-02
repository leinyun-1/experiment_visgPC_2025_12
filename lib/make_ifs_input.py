'''
已存在文件夹a，下有两个目录img和cam，其中img下有8个图片文件，cam下有16个txt文件，每个图片对应两个txt文件(a.png对应a_intrinsic.txt和a_extrinsic.txt)
a_intrinsic.txt 内是3*3的内参矩阵，a_extrinsic.txt内是3*4的外参矩阵，两个文件内的注释行需要忽略（以#开头）
现在，我需要你对8图重命名，根据已有的顺序，将8图命名为zzh_0.png,zzh_6.png,zzh_12.png,,,,,zzh_42.png. 同时重命名对应的相机参数文件。
然后新建一个ProjParams.pkl文件(在a下)，其内容是一个python字典，按照如下方式存储相机参数：
dict[name] = {}
dict[name]['K'] = intrinsic[None]
dict[name]['R'] = extrinsic[:3, :3][None]
dict[name]['t'] = extrinsic[:, 3][None]
其中，name是图片的名称（如zzh_0)，intrinsic从txt文件中读取为numpy格式的3*3矩阵，extrinsic同理。
将该字典存储到ProjParams.pkl中。
'''

import os
import numpy as np
import pickle
from pathlib import Path
import shutil


def read_matrix_from_file(filepath):
    """从txt文件中读取矩阵，忽略注释行（以#开头）"""
    matrix_data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            # 忽略空行和注释行
            if line and not line.startswith('#'):
                row = [float(x) for x in line.split()]
                matrix_data.append(row)
    return np.array(matrix_data)


def process_ifs_input(base_dir='output/ifs_input'):
    """
    处理IFS输入数据：
    1. 重命名图片和相机参数文件
    2. 创建ProjParams.pkl文件
    """
    base_path = Path(base_dir)
    img_dir = base_path / 'img'
    cam_dir = base_path / 'cam'
    
    # 获取所有图片文件，按文件名排序
    img_files = sorted([f for f in img_dir.iterdir() if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png']])
    
    if len(img_files) != 8:
        print(f"警告: 找到 {len(img_files)} 个图片文件，期望8个")
    
    # 新的命名序列：zzh_0, zzh_6, zzh_12, ..., zzh_42
    new_names = [f"zzh_{i*6}" for i in range(8)]
    
    # 存储相机参数的字典
    proj_params = {}
    
    # 重命名文件和读取参数
    for i, old_img_path in enumerate(img_files):
        if i >= len(new_names):
            break
            
        old_name = old_img_path.stem  # 例如: frame_0015
        new_name = new_names[i]  # 例如: zzh_0
        
        # 1. 重命名图片文件（转换为png格式）
        new_img_path = img_dir / f"{new_name}.png"
        if old_img_path.suffix.lower() == '.png':
            shutil.move(str(old_img_path), str(new_img_path))
        else:
            # 如果是jpg，需要转换（这里直接重命名，实际可能需要转换格式）
            # 为了简单，我们保持原格式但改扩展名，或者使用PIL转换
            from PIL import Image
            img = Image.open(old_img_path)
            img.save(new_img_path, 'PNG')
            old_img_path.unlink()  # 删除原文件
        
        print(f"重命名图片: {old_name} -> {new_name}.png")
        
        # 2. 重命名相机参数文件
        old_intrinsic_path = cam_dir / f"{old_name}_intrinsic.txt"
        old_extrinsic_path = cam_dir / f"{old_name}_extrinsic.txt"
        
        new_intrinsic_path = cam_dir / f"{new_name}_intrinsic.txt"
        new_extrinsic_path = cam_dir / f"{new_name}_extrinsic.txt"
        
        if old_intrinsic_path.exists():
            shutil.move(str(old_intrinsic_path), str(new_intrinsic_path))
            print(f"  重命名内参: {old_name}_intrinsic.txt -> {new_name}_intrinsic.txt")
        
        if old_extrinsic_path.exists():
            shutil.move(str(old_extrinsic_path), str(new_extrinsic_path))
            print(f"  重命名外参: {old_name}_extrinsic.txt -> {new_name}_extrinsic.txt")
        
        # 3. 读取矩阵数据
        intrinsic = read_matrix_from_file(new_intrinsic_path)
        extrinsic = read_matrix_from_file(new_extrinsic_path)
        
        # 4. 存储到字典中
        proj_params[new_name] = {
            'K': intrinsic[None],  # 添加batch维度: (1, 3, 3)
            'R': extrinsic[:3, :3][None],  # 提取旋转矩阵并添加batch维度: (1, 3, 3)
            't': extrinsic[:, 3][None]  # 提取平移向量并添加batch维度: (1, 3)
        }
    
    # 5. 保存ProjParams.pkl文件
    pkl_path = base_path / 'ProjParams.pkl'
    with open(pkl_path, 'wb') as f:
        pickle.dump(proj_params, f)
    
    print(f"\n已创建 ProjParams.pkl 文件，包含 {len(proj_params)} 个相机的参数")
    print(f"相机名称: {list(proj_params.keys())}")
    
    return proj_params

def make_t_pose_smplx(path):
    '''
    初始化一个在-1到1空间的T-pose的 smplx ，作为mesh存储在path中。
    '''
    import torch 
    import smplx
    import trimesh 
    # 创建模型
    model = smplx.create("e:\winshare_1\code\pc2\experiments\dataset\SMPLX_NEUTRAL.npz", model_type='smplx', gender='neutral', use_pca=False)
    model.to('cpu')

    # 全零 T-pose参数
    output = model(
        global_orient=torch.zeros(1, 3),
        body_pose=torch.zeros(1, model.NUM_BODY_JOINTS*3),
        left_hand_pose=torch.zeros(1, model.NUM_HAND_JOINTS*3),
        right_hand_pose=torch.zeros(1, model.NUM_HAND_JOINTS*3),
        jaw_pose=torch.zeros(1,3),
        expression=torch.zeros(1, model.num_expression_coeffs),
        betas=torch.zeros(1, model.num_betas)
    )

    # 顶点归一化到 [-1,1]
    vertices = output.vertices.detach().cpu().numpy().squeeze()
    faces = model.faces
    center = (vertices.min(0) + vertices.max(0)) / 2
    scale = (vertices.max(0) - vertices.min(0)).max()
    vertices = (vertices - center) / scale * 2

    # 保存为 OBJ
    trimesh.Trimesh(vertices=vertices, faces=faces).export(path)
    print(f"[+] Saved T-pose SMPL-X mesh to {path}")


def mask_from_img(root):
    '''
    root 下 image文件夹下有不定图片文件
    现需要从每一图片中提取前景人物的mask（为1处代表人物），存储为"图片名_mask.png",存储在root 下 mask文件夹下（需要新建立）
    '''
    """
    从 root/image 文件夹下所有图片提取前景人物 mask，
    mask 为 1 表示人物，0 表示背景，
    保存为 root/mask/<图片名>_mask.png
    """

    import os
    import cv2
    import numpy as np
    from rembg import remove
    img_dir = os.path.join(root, "image")
    mask_dir = os.path.join(root, "mask")
    os.makedirs(mask_dir, exist_ok=True)

    # 获取图片文件列表
    img_files = [f for f in os.listdir(img_dir) 
                 if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

    if not img_files:
        print(f"[!] No images found in {img_dir}")
        return

    for img_name in img_files:
        img_path = os.path.join(img_dir, img_name)
        # 读取图片
        img = cv2.imread(img_path)
        if img is None:
            print(f"[!] Failed to read {img_path}, skipping")
            continue

        # 使用 rembg 提取 alpha 通道
        result = remove(img)
        # rembg 返回 RGBA
        if result.shape[2] == 4:
            alpha = result[:, :, 3]
        else:
            # 如果没有 alpha 通道，全部标记为前景
            alpha = np.ones(result.shape[:2], dtype=np.uint8) * 255

        # 转成二值 mask (0/1)
        mask = (alpha > 127).astype(np.uint8)

        # 保存 mask 图
        mask_save_path = os.path.join(mask_dir, os.path.splitext(img_name)[0] + "_mask.png")
        cv2.imwrite(mask_save_path, mask * 255)
        print(f"[+] Saved mask: {mask_save_path}")


def turn_cam_from_txt_to_pkl(base_dir='output/ifs_input/render'):
    '''
    cam目录下，有8视角的相机内外参文件，总共16个txt文件（*_extrinsic.txt,*_intrinsic.txt)
    现在需要读取这些相机参数，存储进cam目录同级的 ProjParams.pkl文件中，具体读取的方式和存储的数据格式，阅读
    本py文件开头注释可得到。
    '''
    base_path = Path(base_dir)
    cam_dir = base_path / 'cam_1'

    if not cam_dir.exists():
        print(f"[!] cam folder does not exist: {cam_dir}")
        return

    # 读取所有 txt
    intrinsic_files = sorted(cam_dir.glob("*_intrinsic.txt"))
    extrinsic_files = sorted(cam_dir.glob("*_extrinsic.txt"))

    if len(intrinsic_files) == 0 or len(extrinsic_files) == 0:
        print("[!] No intrinsic/extrinsic txt files detected.")
        return
    
    # 名称一致性检查
    intrinsic_names = {f.stem.replace("_intrinsic", "") for f in intrinsic_files}
    extrinsic_names = {f.stem.replace("_extrinsic", "") for f in extrinsic_files}

    names = sorted(list(intrinsic_names.intersection(extrinsic_names)))

    if len(names) == 0:
        print("[!] No matching camera name pairs.")
        return

    print(f"[+] Detected {len(names)} camera views.")

    proj_params = {}

    for name in names:
        intr_path = cam_dir / f"{name}_intrinsic.txt"
        extr_path = cam_dir / f"{name}_extrinsic.txt"

        if not intr_path.exists() or not extr_path.exists():
            print(f"[!] Missing intrinsic/extrinsic for {name}, skipping.")
            continue

        # 读取矩阵
        intrinsic = read_matrix_from_file(intr_path)
        extrinsic = read_matrix_from_file(extr_path)

        if intrinsic.shape != (3, 3):
            print(f"[!] Warning: intrinsic for {name} is not 3×3, got {intrinsic.shape}")

        if extrinsic.shape[0] < 3 or extrinsic.shape[1] < 4:
            print(f"[!] Warning: extrinsic for {name} is not 3×4, got {extrinsic.shape}")

        K = intrinsic[None]
        R = extrinsic[:3, :3][None]
        t = extrinsic[:3, 3][None]   # extrinsic[:, 3] 会产生 shape (4,) ，这里必须取前3

        proj_params[name] = dict(K=K, R=R, t=t)

        print(f"[+] Loaded camera: {name}")

    # 保存 pkl
    out_path = base_path / "ProjParams.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(proj_params, f)

    print(f"\n[✓] Saved ProjParams.pkl with {len(proj_params)} cameras → {out_path}")
    return proj_params


if __name__ == "__main__":
    #process_ifs_input('output/ifs_input')
    #make_t_pose_smplx('output/ifs_input/smplx/zzh/mesh_smplx.obj')
    #mask_from_img('output/ifs_input/render')
    turn_cam_from_txt_to_pkl()