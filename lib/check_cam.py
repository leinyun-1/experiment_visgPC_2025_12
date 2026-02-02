'''
已存在文件夹a，下有两个目录img和cam，其中img下有8个图片文件，cam下有16个txt文件，每个图片对应两个txt文件(a.png对应a_intrinsic.txt和a_extrinsic.txt)
a_intrinsic.txt 内是3*3的内参矩阵，a_extrinsic.txt内是3*4的外参矩阵，两个文件内的注释行需要忽略（以#开头）
点云文件在 output/colmap_proj_round_video/sparse/0/points3D.txt 中。
现在我需要你将点云分别用8个视角的相机参数进行投影，将投影结果以红色点标注在对应视角图片上（超出图像范围则忽视），以此检查相机参数是否正确
'''
#!/usr/bin/env python3
"""
project_pointcloud_views.py

Usage:
    python project_pointcloud_views.py
    python project_pointcloud_views.py --root . --images_dir a/img --cams_dir a/cam --points_file output/colmap_proj_round_video/sparse/0/points3D.txt

输出：output/overlays/<image_basename>_proj.png
"""

import os
import sys
import argparse
import numpy as np
import cv2
import re
import pickle
import trimesh

def read_text_flexible(path):
    """读取文本文件，尝试多种编码并返回字符串内容。"""
    with open(path, 'rb') as f:
        raw = f.read()
    for enc in ('utf-8', 'utf-8-sig', 'cp936', 'gbk', 'latin1'):
        try:
            return raw.decode(enc)
        except Exception:
            continue
    # 最后回退
    return raw.decode('latin1', errors='replace')

def read_matrix_from_file(path):
    """
    读取矩阵文件，忽略以 # 开头的注释行。
    支持空格或制表符分隔，返回 numpy 数组。
    """
    txt = read_text_flexible(path)
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip() and not ln.strip().startswith('#')]
    data = []
    for ln in lines:
        # 只取行中数字部分（防止行末有注释）
        parts = re.split(r'[\s,]+', ln.strip())
        # 过滤非数字项（万一）
        row = []
        for p in parts:
            try:
                row.append(float(p))
            except:
                pass
        if row:
            data.append(row)
    if not data:
        raise ValueError(f"No numeric rows found in matrix file: {path}")
    return np.array(data, dtype=float)
    
def parse_colmap_points(points_path):
    """
    重载：如果输入为 .obj 文件，则从 OBJ 的 `v x y z` 行中读取点云。
    如果为 .txt（COLMAP points3D.txt），则仍使用原逻辑。

    返回 (N,3) float32 数组
    """
    _, ext = os.path.splitext(points_path)
    ext = ext.lower()

    if ext == ".obj":
        return _parse_obj_points(points_path)
    else:
        # 使用你原来的 COLMAP 解析逻辑
        return _parse_colmap_points(points_path)

def _parse_colmap_points(points_path):
    """
    解析 COLMAP points3D.txt
    格式（每行）:
    POINT3D_ID X Y Z R G B ERROR TRACK_LENGTH TRACK...
    忽略 # 注释行
    返回 Nx3 的坐标数组（float）。
    """
    txt = read_text_flexible(points_path)
    pts = []
    for ln in txt.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith('#'):
            continue
        parts = re.split(r'\s+', ln)
        # 至少需要前4项：ID X Y Z
        if len(parts) < 4:
            continue
        try:
            x = float(parts[1]); y = float(parts[2]); z = float(parts[3])
            pts.append([x, y, z])
        except:
            # 如果首列不是 id（某些变体），尝试把前 3 个数字当作 xyz
            nums = []
            for p in parts:
                try:
                    nums.append(float(p))
                except:
                    pass
            if len(nums) >= 3:
                pts.append(nums[:3])
    if not pts:
        raise ValueError(f"No points parsed from {points_path}")
    return np.array(pts, dtype=float)

def _parse_obj_points(path):
    """
    从 OBJ 文件读取点云 (v x y z)
    忽略 vn, vt, f, 注释行。
    """
    txt = read_text_flexible(path)
    pts = []

    for ln in txt.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith('#'):
            continue
        if ln.startswith('v '):  # 必须是顶点，不是 vt/vn
            parts = re.split(r'\s+', ln)[1:]  # 去掉 'v'
            if len(parts) < 3:
                continue
            try:
                x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                pts.append([x, y, z])
            except:
                # 万一格式奇怪，尽量提取可能的数字
                nums = []
                for p in parts:
                    try:
                        nums.append(float(p))
                    except:
                        pass
                if len(nums) >= 3:
                    pts.append(nums[:3])

    if not pts:
        raise ValueError(f"No vertex points found in OBJ: {path}")

    return np.array(pts, dtype=float)

def project_points(points_world, K, extrinsic_3x4):
    """
    将世界坐标点投影到图像平面
    points_world: (N,3)
    K: (3,3)
    extrinsic_3x4: (3,4)  world->camera  (Xc = R*Xw + t)
    返回二维像素坐标 (N,2) 和 depths (N,)
    """
    # 转换为相机坐标
    R = extrinsic_3x4[:, :3]
    t = extrinsic_3x4[:, 3].reshape(3,1)
    Xw = points_world.T  # (3,N)
    Xc = R @ Xw + t     # (3,N)
    zs = Xc[2, :]
    # 过滤深度<=0 之后再投影
    eps = 1e-8
    valid = zs > eps
    # 投影
    pix = K @ Xc  # (3,N)
    u = pix[0, :] / (pix[2, :] + eps)
    v = pix[1, :] / (pix[2, :] + eps)
    coords = np.vstack((u, v)).T  # (N,2)
    return coords, zs, valid

def main(root, images_dir, cams_dir, points_file, out_dir, radius, color_bgr):
    os.makedirs(out_dir, exist_ok=True)

    # 读取点云
    print(f"[+] Reading points from: {points_file}")
    points_world = parse_colmap_points(points_file)
    print(f"[+] Loaded {len(points_world)} points")

    # 列出图片
    img_files = sorted([f for f in os.listdir(images_dir) if f.lower().endswith(('.png','.jpg','.jpeg','.bmp'))])
    if not img_files:
        print("ERROR: No image files found in", images_dir)
        return

    for img_name in img_files:
        base, _ = os.path.splitext(img_name)
        img_path = os.path.join(images_dir, img_name)
        intrinsic_path = os.path.join(cams_dir, f"{base}_intrinsic.txt")
        extrinsic_path = os.path.join(cams_dir, f"{base}_extrinsic.txt")

        if not os.path.exists(intrinsic_path) or not os.path.exists(extrinsic_path):
            print(f"[!] skipping {img_name}: missing intrinsic or extrinsic file ({intrinsic_path}, {extrinsic_path})")
            continue

        try:
            K = read_matrix_from_file(intrinsic_path)
            extrinsic = read_matrix_from_file(extrinsic_path)
        except Exception as e:
            print(f"[!] Failed to read camera params for {img_name}: {e}")
            continue

        # 校验尺寸
        if K.shape != (3,3):
            print(f"[!] intrinsic {intrinsic_path} shape {K.shape} != (3,3), attempting to reshape/trim")
            if K.size >= 9:
                K = K.flatten()[:9].reshape(3,3)
            else:
                print(f"[!] intrinsic invalid, skip {img_name}")
                continue
        if extrinsic.shape[0] == 4 and extrinsic.shape[1] == 4:
            # 如果给的是 4x4（齐次），截取前3行
            extrinsic_3x4 = extrinsic[:3, :4]
        elif extrinsic.shape == (3,4):
            extrinsic_3x4 = extrinsic
        elif extrinsic.shape == (3,3):
            # 如果只有 R（3x3），没有 t，尝试补 0
            extrinsic_3x4 = np.hstack((extrinsic, np.zeros((3,1))))
        else:
            # 尝试从更多数字中获取前 12 个
            flat = extrinsic.flatten()
            if flat.size >= 12:
                extrinsic_3x4 = flat[:12].reshape(3,4)
            else:
                print(f"[!] extrinsic {extrinsic_path} shape {extrinsic.shape} not recognized")
                continue

        # 这里假设 extrinsic_3x4 给的是 world -> camera 变换: Xc = R*Xw + t
        # 如果你的 extrinsic 是 camera->world，那么需要把它取逆（见下方注释）
        # 如果不确定，可以尝试切换 invert_extrinsic=True 观察效果
        invert_extrinsic = False
        if invert_extrinsic:
            # 将 3x4 转为 4x4 齐次矩阵再求逆
            E = np.vstack((extrinsic_3x4, [0,0,0,1]))
            E_inv = np.linalg.inv(E)
            extrinsic_3x4 = E_inv[:3, :4]

        # 读取图像
        img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            # fallback to cv2.imread
            img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"[!] failed to read image {img_path}")
            continue
        h, w = img.shape[:2]

        # 投影点
        coords, depths, valid_depth = project_points(points_world, K, extrinsic_3x4)

        # 在图像上标注
        overlay = img.copy()
        count_drawn = 0
        for i, (xy, z, ok) in enumerate(zip(coords, depths, valid_depth)):
            if not ok:
                continue
            u, v = xy
            # 四舍五入为整数像素
            ui = int(round(u))
            vi = int(round(v))
            if 0 <= ui < w and 0 <= vi < h:
                # 绘制小圆点（BGR）
                cv2.circle(overlay, (ui, vi), radius, color_bgr, -1, lineType=cv2.LINE_AA)
                count_drawn += 1

        out_path = os.path.join(out_dir, f"{base}_proj.png")
        # 使用 imencode + tofile 以支持包含中文路径
        ext = os.path.splitext(out_path)[1]
        success, encimg = cv2.imencode(ext, overlay)
        if success:
            with open(out_path, 'wb') as f:
                f.write(encimg.tobytes())
            print(f"[+] Saved overlay for {img_name} -> {out_path}   (drawn {count_drawn} points)")
        else:
            print(f"[!] Failed to encode image for {img_name}")

    print("[+] Done.")

def make_new_extrinsic():
    '''
    我现在有8张rgb图片和对应的相机参数内外参数，同时有对应的点云文件。 这些文件的位置和组织形式、读取方式，你通过阅读本py
    文件其他处内容可得知。 如何读取相机参数+如何利用相机参数进行投影，同样可以找到答案。
    在点云文件中，有很多噪点，围绕着真正需要的物体点云——命名为人体点云。
    任务1: 利用8视图rgb对应的8视图mask（位置在output/ifs_input/render/mask,命名为对应rgb图片名称_mask.png'，筛选出目标点云，也就是投影后落在至少6个mask内的点云保留。
    存储筛选后的点云到 output/ifs_input/mesh/ 下，命名为 zzh.obj(利用trimesh存储为obj格式，不用输入点云的txt格式)
    任务2: 筛选后人体点云所处的bbox的大小大约是2*3*3，中心位置不明确。 我现在需要你把点云调整为bbox大小为2*2*2，同时中心位置在坐标原点处，也就是对点云
    施加一个旋转伸缩变换，存储变换后的点云到output/ifs_input/mesh/zzh.obj下，同时将点云变换矩阵的逆矩阵作用到外参的4*4矩阵上（3*4加一行0 0 0 1 得到），
    以此构造一个新点云、新相机参数、原8视角图片的对应组合，使得新点云乘以新相机参数仍然可以落在已有的8视角rgb图片上。 存储新相机内外参数到output/ifs_input/render/cam_1下，命名
    方式和同级cam目录下文件相同
    '''
    root = '.'
    images_dir = os.path.join(root, 'output', 'ifs_input', 'render', 'image')
    cams_dir = os.path.join(root, 'output', 'ifs_input', 'render', 'cam')
    masks_dir = os.path.join(root, 'output', 'ifs_input', 'render', 'mask')
    mesh_out_dir = os.path.join(root, 'output', 'ifs_input', 'mesh')
    cam_out_dir = os.path.join(root, 'output', 'ifs_input', 'render', 'cam_1')
    points_file = os.path.join(root, 'output', 'colmap_proj_round_video', 'sparse', '0', 'points3D.txt')

    os.makedirs(mesh_out_dir, exist_ok=True)
    os.makedirs(cam_out_dir, exist_ok=True)

    print('[*] Loading original point cloud from', points_file)
    pts = parse_colmap_points(points_file)  # (N,3)
    N = pts.shape[0]
    print(f'[*] loaded {N} points')

    # load image list and corresponding cams
    img_files = sorted([f for f in os.listdir(images_dir) if f.lower().endswith(('.png','.jpg','.jpeg','.bmp'))])
    if len(img_files) == 0:
        raise RuntimeError('No images found in ' + images_dir)

    # load intrinsics and extrinsics for these images
    cams = []  # list of dicts: {'base','K','E3x4','img_path','mask_path','w','h'}
    for img_name in img_files:
        base, _ = os.path.splitext(img_name)
        Kp = os.path.join(cams_dir, f"{base}_intrinsic.txt")
        Ep = os.path.join(cams_dir, f"{base}_extrinsic.txt")
        mp = os.path.join(masks_dir, f"{base}_mask.png")
        imgp = os.path.join(images_dir, img_name)
        if not (os.path.exists(Kp) and os.path.exists(Ep) and os.path.exists(mp)):
            print(f'[!] skipping view {img_name}, missing cam/mask')
            continue
        K = read_matrix_from_file(Kp)
        E = read_matrix_from_file(Ep)
        # normalize shapes like before
        if K.shape != (3,3):
            if K.size >= 9:
                K = K.flatten()[:9].reshape(3,3)
            else:
                raise RuntimeError('Intrinsic invalid: ' + Kp)
        if E.shape[0] == 4 and E.shape[1] == 4:
            E3x4 = E[:3,:4]
        elif E.shape == (3,4):
            E3x4 = E
        else:
            flat = E.flatten()
            if flat.size >= 12:
                E3x4 = flat[:12].reshape(3,4)
            else:
                raise RuntimeError('Extrinsic invalid: ' + Ep)

        img = cv2.imdecode(np.fromfile(imgp, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            img = cv2.imread(imgp, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError('Failed to read image ' + imgp)
        h,w = img.shape[:2]
        mask = cv2.imdecode(np.fromfile(mp, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            mask = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError('Failed to read mask ' + mp)

        cams.append({'base': base, 'K':K, 'E3x4':E3x4, 'img_path':imgp, 'mask_path':mp, 'w':w, 'h':h, 'mask':mask})

    if len(cams) < 1:
        raise RuntimeError('No valid camera views found')

    print(f'[*] Using {len(cams)} views for mask voting')

    # For each camera, project all points and check mask hit
    votes = np.zeros((pts.shape[0],), dtype=np.int32)
    for ci, cam in enumerate(cams):
        K = cam['K']; E3x4 = cam['E3x4']
        coords, depths, valid = project_points(pts, K, E3x4)
        mask = cam['mask']
        h,w = cam['h'], cam['w']
        # for each point that is valid and projects inside image, check mask
        for i in range(pts.shape[0]):
            if not valid[i]:
                continue
            u,v = coords[i]
            ui = int(round(u)); vi = int(round(v))
            if ui < 0 or ui >= w or vi < 0 or vi >= h:
                continue
            # mask value > 127 treated as foreground
            if mask[vi, ui] > 127:
                votes[i] += 1
        print(f'  view {ci}: votes updated (current nonzero votes {np.count_nonzero(votes)})')

    # keep points that have votes >= 6
    keep_mask = votes >= 6
    kept_pts = pts[keep_mask]
    print(f'[*] kept {kept_pts.shape[0]} points out of {pts.shape[0]} (>=6 votes)')

    if kept_pts.shape[0] == 0:
        raise RuntimeError('No points kept after masking')

    # 保存到 obj (初始保留点云)
    mesh_path = os.path.join(mesh_out_dir, 'zzh.obj')
    def save_obj(points, path):
        if trimesh is not None:
            try:
                pc = trimesh.Trimesh(vertices=points, process=False)
                pc.export(path)
                return
            except Exception as e:
                print('[!] trimesh export failed, fallback to manual OBJ writer:', e)
        # fallback: write vertices only
        with open(path, 'w') as f:
            for p in points:
                f.write('v {:.6f} {:.6f} {:.6f}\n'.format(p[0], p[1], p[2]))
        print('[*] wrote OBJ (vertices only) to', path)

    save_obj(kept_pts, mesh_path)
    print('[*] saved filtered point cloud to', mesh_path)

    # 现在对 kept_pts 做 PCA 对齐、缩放（各向同性或非等比）和居中
    # 目标 bbox 2x2x2
    target_dim = np.array([2.0, 2.0, 2.0])

    # 计算 PCA (covariance) 来得到旋转矩阵
    centroid = kept_pts.mean(axis=0)
    X = kept_pts - centroid
    # SVD for PCA
    U, S, Vt = np.linalg.svd(X.T, full_matrices=False)
    R = U  # columns are principal axes
    # Ensure right-handed
    if np.linalg.det(R) < 0:
        R[:, -1] *= -1

    X_rot = (R.T @ X.T).T  # rotate points into PCA frame

    # compute bbox in PCA frame
    mins = X_rot.min(axis=0)
    maxs = X_rot.max(axis=0)
    cur_sizes = maxs - mins
    # avoid zero sizes
    cur_sizes[cur_sizes < 1e-6] = 1e-6

    # # ------------非等比缩放，人体bbox填充2*2*2
    # # compute per-axis scale to map to target_dim
    # scales = target_dim / cur_sizes
    # # We'll use anisotropic scaling to exactly match 2x2x2
    # S_mat = np.diag(scales)

    # -------- 等比缩放：使用最大尺寸作为基准 --------
    target_size = 2
    max_len = cur_sizes.max()
    s = target_size / max_len        # uniform scale

    S_mat = np.diag([s, s, s])       # uniform scaling

    # Compose transform M that maps original point to new point: X_new = M * X_old_h
    # Steps: translate by -centroid, rotate by R.T? We used R such that X_rot = R.T*(X - centroid)
    # So X_rot = R.T*(X - c). Then scaled: X_scaled = S_mat * X_rot. Then final we want center at origin -> after these ops, center is at some location; ensure center at origin by translating
    # Combine: X_new = S_mat * R.T * (X - centroid)
    # This is linear + translation: X_new = (S_mat*R.T) * X + (-S_mat*R.T*centroid)
    A = S_mat @ R.T  # 3x3
    t = -A @ centroid  # 3,

    # build homogeneous matrix M (4x4) mapping old->new
    M = np.eye(4, dtype=float)
    M[:3, :3] = A
    M[:3, 3] = t

    # Apply M to kept_pts to compute transformed points
    ones = np.ones((kept_pts.shape[0],1))
    hom = np.hstack([kept_pts, ones])
    transformed = (M @ hom.T).T[:, :3]

    # Verify bbox of transformed is approx target
    t_mins = transformed.min(axis=0)
    t_maxs = transformed.max(axis=0)
    t_sizes = t_maxs - t_mins
    print('[*] transformed bbox sizes:', t_sizes)

    # 保存变换后的点云（覆盖 zzh.obj）
    save_obj(transformed, mesh_path)
    print('[*] saved transformed point cloud to', mesh_path)

    # 计算 M^{-1}
    M_inv = np.linalg.inv(M)

    # 现在遍历相机，将每个外参（3x4 -> 4x4）变换为 E_new = E_old_4x4 @ M_inv
    for cam in cams:
        base = cam['base']
        K = cam['K']
        E3x4 = cam['E3x4']
        # build E_old_4x4
        E4 = np.eye(4, dtype=float)
        E4[:3, :4] = E3x4
        E_new_4 = E4 @ M_inv
        E_new_3x4 = E_new_4[:3, :4]

        # write intrinsic (unchanged) and extrinsic (new) to cam_out_dir
        kin_path = os.path.join(cam_out_dir, f"{base}_intrinsic.txt")
        ext_path = os.path.join(cam_out_dir, f"{base}_extrinsic.txt")
        # write K
        with open(kin_path, 'w') as f:
            f.write('# intrinsic matrix\n')
            for r in range(3):
                f.write(' '.join(['{:.9f}'.format(x) for x in K[r]]) + '\n')
        # write extrinsic (3x4)
        with open(ext_path, 'w') as f:
            f.write('# extrinsic matrix (3x4) world->camera\n')
            for r in range(3):
                f.write(' '.join(['{:.9f}'.format(x) for x in E_new_3x4[r]]) + '\n')

    print('[*] wrote new camera files to', cam_out_dir)
    print('[*] finished make_new_extrinsic. Transform M and its inverse:')
    print(M)
    print(M_inv)

def make_new_extrinsic_1():
    '''
    root/mesh/zzh.obj 是三维点云
    root/render/ProjParam.pkl 里存储着内外参数
    读取参数的方式参考本文件中另一个函数 make_new_extrinsic()
    现在我需要对点云和外参同时进行变换，确保投影之后结果不变。
    我需要对点云的变换是： 面对z轴负方向，将点云绕z轴顺时针旋转90度。将变换后的点云的bbox的中心移动到原点处。
    将对应点云变换矩阵的逆矩阵作用到外参的4*4矩阵上。
    将变化后的点云存储为zzh_1.obj(原位置)，变化后的外参和原先的内参存储到ProjParam_1.pkl（原位置）。
    '''
    # 路径假设与 make_new_extrinsic 一致：基于 output/ifs_input 目录
    root = os.path.join('.', 'output', 'ifs_input')
    mesh_dir = os.path.join(root, 'mesh')
    render_dir = os.path.join(root, 'render')

    mesh_in = os.path.join(mesh_dir, 'zzh.obj')
    mesh_out = os.path.join(mesh_dir, 'zzh_1.obj')
    pkl_in = os.path.join(render_dir, 'ProjParams.pkl')
    pkl_out = os.path.join(render_dir, 'ProjParams_1.pkl')
    cam_out_dir = os.path.join(render_dir, 'cam_2')

    if not os.path.exists(mesh_in):
        raise FileNotFoundError(f"Point cloud not found: {mesh_in}")
    if not os.path.exists(pkl_in):
        raise FileNotFoundError(f"Camera params not found: {pkl_in}")

    # 1) 读取点云（OBJ 支持）
    pts = parse_colmap_points(mesh_in)
    print(f"[*] loaded point cloud: {pts.shape[0]} points")

    # 2) 构造绕 z 轴 +90° 的旋转矩阵（面对 -z 时的顺时针）
    theta = np.pi #/ 2.0
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    Rz = np.array([[cos_t, -sin_t, 0.0],
                   [sin_t,  cos_t, 0.0],
                   [0.0,    0.0,   1.0]], dtype=float)

    rotated = (Rz @ pts.T).T

    # 3) 将旋转后点云的 bbox 中心平移到原点
    mins = rotated.min(axis=0)
    maxs = rotated.max(axis=0)
    center = (mins + maxs) / 2.0
    translated = rotated - center

    # 4) 构造点云变换矩阵 M（作用在旧点上得到新点）
    M = np.eye(4, dtype=float)
    M[:3, :3] = Rz
    M[:3, 3] = -center
    M_inv = np.linalg.inv(M)

    # 5) 保存新点云
    def _save_obj(points, path):
        if trimesh is not None:
            try:
                trimesh.Trimesh(vertices=points, process=False).export(path)
                return
            except Exception as e:
                print('[!] trimesh export failed, fallback to manual OBJ writer:', e)
        with open(path, 'w') as f:
            for p in points:
                f.write('v {:.6f} {:.6f} {:.6f}\n'.format(p[0], p[1], p[2]))

    _save_obj(translated, mesh_out)
    print(f"[*] saved transformed point cloud to {mesh_out}")

    # 6) 读取 ProjParam.pkl 并更新外参
    with open(pkl_in, 'rb') as f:
        params = pickle.load(f)

    os.makedirs(cam_out_dir, exist_ok=True)

    new_params = {}
    for name, data in params.items():
        K = np.array(data.get('K'))
        R = np.array(data.get('R'))
        t = np.array(data.get('t'))

        R_mat = R[0] if R.ndim == 3 else R
        t_vec = t[0] if t.ndim == 2 else t

        E4 = np.eye(4, dtype=float)
        E4[:3, :3] = R_mat
        E4[:3, 3] = t_vec

        E_new = E4 @ M_inv
        R_new = E_new[:3, :3]
        t_new = E_new[:3, 3]

        # 保持与输入相同的维度约定
        if R.ndim == 3:
            R_out = R_new[None]
        else:
            R_out = R_new
        if t.ndim == 2:
            t_out = t_new[None]
        else:
            t_out = t_new

        new_params[name] = {
            'K': K,
            'R': R_out,
            't': t_out
        }

        # 同步输出 cam_2 下的 txt 文件
        kin_path = os.path.join(cam_out_dir, f"{name}_intrinsic.txt")
        ext_path = os.path.join(cam_out_dir, f"{name}_extrinsic.txt")
        with open(kin_path, 'w') as f:
            f.write('# intrinsic matrix\n')
            for r in range(3):
                f.write(' '.join(['{:.9f}'.format(x) for x in K.reshape(3, 3)[r]]) + '\n')
        with open(ext_path, 'w') as f:
            f.write('# extrinsic matrix (3x4) world->camera\n')
            for r in range(3):
                f.write(' '.join(['{:.9f}'.format(x) for x in E_new[:3, :4][r]]) + '\n')

        print(f"  updated camera: {name}")

    with open(pkl_out, 'wb') as f:
        pickle.dump(new_params, f)

    print(f"[*] wrote updated cameras to {pkl_out}")
    print("[*] transform M and inverse:")
    print(M)
    print(M_inv)
    return M, M_inv

def show_cam_and_pts():
    '''
    本文件首部，已经说明了相机参数存储结构和读取方式。
    '''


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Project COLMAP points to images using given intrinsics/extrinsics.")
    parser.add_argument('--root', default='.', help='project root (default: current dir)')
    parser.add_argument('--images_dir', default=os.path.join('output/ifs_input/render','image'), help='images dir relative to root')
    parser.add_argument('--cams_dir', default=os.path.join('output/ifs_input/render','cam_2'), help='camera params dir relative to root')
    # parser.add_argument('--points_file', default=os.path.join('output','colmap_proj_round_video','sparse','0','points3D.txt'),
    #                     help='path to points3D.txt (COLMAP)')
    parser.add_argument('--points_file', default=os.path.join('output','ifs_input/mesh/zzh.obj'),
                        help='path to points3D.txt (COLMAP)')
    parser.add_argument('--out_dir', default=os.path.join('output','overlays/after_after_cam_pts'), help='where to save overlays')
    parser.add_argument('--radius', type=int, default=2, help='radius of plotted points')
    parser.add_argument('--color', default='red', choices=['red','green','blue','white','yellow'], help='point color')
    args = parser.parse_args()

    color_map = {
        'red': (0,0,255),
        'green': (0,255,0),
        'blue': (255,0,0),
        'white': (255,255,255),
        'yellow': (0,255,255)
    }

    root = args.root
    images_dir = args.images_dir if os.path.isabs(args.images_dir) else os.path.join(root, args.images_dir)
    cams_dir = args.cams_dir if os.path.isabs(args.cams_dir) else os.path.join(root, args.cams_dir)
    points_file = args.points_file if os.path.isabs(args.points_file) else os.path.join(root, args.points_file)
    out_dir = args.out_dir if os.path.isabs(args.out_dir) else os.path.join(root, args.out_dir)

    main(root, images_dir, cams_dir, points_file, out_dir, args.radius, color_map.get(args.color, (0,0,255)))
    #make_new_extrinsic()
    #make_new_extrinsic_1()