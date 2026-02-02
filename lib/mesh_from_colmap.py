'''
输入来自colmap输出的points3D.txt，从中提取置信度高的3d点（error比较低），将点云子集进行泊松重建，得到mesh，存储为x.obj文件。
可以调用trimesh库
'''

import numpy as np
#import open3d as o3d
import trimesh
import re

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

def read_colmap_points(path):
    """
    解析 COLMAP points3D.txt
    返回：
        points:  Nx3 的 xyz
        errors:  N 的误差（越低越可信）
    """
    txt = read_text_flexible(path)
    pts = []
    errors = []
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
            err = float(parts[7])
            errors.append(err)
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
        raise ValueError(f"No points parsed from {path}")
    return np.array(pts, dtype=float),np.array(errors, dtype=float)


# def poisson_reconstruction(points_xyz, depth=9, scale=1.2):
#     """
#     调用 Open3D 进行泊松重建
#     points_xyz: Nx3 numpy
#     """
#     pcd = o3d.geometry.PointCloud()
#     pcd.points = o3d.utility.Vector3dVector(points_xyz)

#     # 估计法线
#     pcd.estimate_normals(
#         search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30)
#     )
#     pcd.orient_normals_consistent_tangent_plane(30)

#     # 泊松重建
#     print("[*] Running Poisson Reconstruction ...")
#     mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
#         pcd, depth=depth, scale=scale
#     )
#     print("[+] Poisson done.")

#     # 移除低密度区域（可选）
#     densities = np.asarray(densities)
#     density_threshold = np.percentile(densities, 5)
#     vertices_to_keep = densities > density_threshold
#     mesh = mesh.select_by_index(np.where(vertices_to_keep)[0])

#     return mesh


def save_mesh_as_obj(mesh, filename):
    """
    使用 trimesh 保存 obj
    """
    tm = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices),
        faces=np.asarray(mesh.triangles),
        process=False
    )
    tm.export(filename)
    print(f"[+] Saved mesh to {filename}")


def save_points(points, out_path="x.obj"):
    """
    使用 trimesh 存储点云为 OBJ（或 PLY/XYZ）
    """
    cloud = trimesh.points.PointCloud(points)
    cloud.export(out_path)
    print(f"[INFO] Saved point cloud to {out_path}")

if __name__ == "__main__":
    input_path = r"output\colmap_proj_round_video\sparse\0\points3D.txt"   # 改成你的路径
    output_obj = "output\ifs_input\smplx\zzh\mesh_smplx.obj"

    # -----------------------------
    # Step 1: 读取 COLMAP 点云
    # -----------------------------
    xyz, err = read_colmap_points(input_path)
    print(f"[+] Loaded {len(xyz)} points from COLMAP")

    # -----------------------------
    # Step 2: 通过 error 过滤高置信度点
    # error 越小越好，一般取前 20% 或 error < threshold
    # -----------------------------
    percentile = 30  # 取误差最小的前 20%
    th = np.percentile(err, percentile)

    good_points = xyz[err <= th]
    print(f"[+] Selected {len(good_points)} high-confidence points (error <= {th:.4f})")

    if len(good_points) < 100:
        print("[-] Too few points for Poisson Reconstruction! Aborting.")
        exit()
    
    save_points(good_points, output_obj)

    # # -----------------------------
    # # Step 3: 泊松重建
    # # -----------------------------
    # mesh = poisson_reconstruction(good_points, depth=9, scale=1.2)

    # # -----------------------------
    # # Step 4: 保存 OBJ
    # # -----------------------------
    # save_mesh_as_obj(mesh, output_obj)
