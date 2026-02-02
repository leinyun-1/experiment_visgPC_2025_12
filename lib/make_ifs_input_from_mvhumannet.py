"""
从 MVHumanNet 样本准备 IFS 输入数据。

MVHumanNet 目录结构（单主体）:
    root/
      images_lr/{cam_id}/{time}_img.png
      fmask_lr/{cam_id}/{time}_img_fmask.png
      camera_extrinsics.json
      camera_intrinsics.json

camera_extrinsics.json 结构：
{
    "intrinsics": [
        [1787.04, 0, 1223.5],
        [0, 1787.04, 1023.5],
        [0, 0, 1]
    ],
    "dist": []
}
camera_intrinsics.json 结构：
{
    "0_0_22236222.png": {
        "focal_length": [1787.04, 1787.04],
        "image_center": [1223.5, 1023.5],
        "translation": [-20.8065, 565.122, 1596.82],
        "camera_pos": [-569.558, 1240.44, -1003.26],
        "quaternion": [-0.782344, 0.581479, 0.130628, 0.18099],
        "rotation": [
            [0.900358, 0.435108, 0.00609226],
            [-0.131279, 0.25825, 0.957117],
            [0.414875, -0.862548, 0.289638]
        ]
    },
}

目标 IFS 目录（out_root 默认为 output/ifs_input）:
    out_root/render/image/{sub}_{vid}.png
    out_root/render/mask/{sub}_{vid}_mask.png
    out_root/render/ProjParams.pkl
    （如有，可在 out_root/smplx/{sub}/mesh_smplx.obj 放置 SMPLX 网格）

ProjParams.pkl 结构:
    params[name] = {
        "K": intrinsic[None],          # (1,3,3)
        "R": extrinsic[:3, :3][None],  # (1,3,3)
        "t": extrinsic[:3, 3][None],   # (1,3)
    }
    name = f"{sub}_{vid}"

只需一个时间戳。若存在公共时间戳则选最早的公共值，否则每个相机取首帧。相机通过 cam_id 均匀采样 8 个。
"""

import argparse
import json
import os
import pickle
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import cv2
from PIL import Image
import trimesh


def _read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _to_matrix(candidate) -> Optional[np.ndarray]:
    """
    将嵌套列表/字典/标量列表转换为 3x3 或 3x4 矩阵，失败返回 None。
    """
    arr = None
    if candidate is None:
        return None
    if isinstance(candidate, dict):
        # 尝试常见字段
        for key in ["K", "intrinsic", "matrix", "mtx", "cam_intrinsic", "data"]:
            if key in candidate:
                arr = np.array(candidate[key], dtype=float)
                break
        if arr is None and "rows" in candidate and "cols" in candidate and "values" in candidate:
            rows = int(candidate["rows"])
            cols = int(candidate["cols"])
            vals = np.array(candidate["values"], dtype=float)
            arr = vals.reshape(rows, cols)
    else:
        arr = np.array(candidate, dtype=float)

    if arr is None:
        return None

    if arr.shape == (4, 4):
        return arr[:3, :4]
    if arr.shape == (3, 4):
        return arr
    if arr.shape == (3, 3):
        return arr
    flat = arr.flatten()
    if flat.size >= 12:
        return flat[:12].reshape(3, 4)
    if flat.size >= 9:
        return flat[:9].reshape(3, 3)
    return None


def parse_intrinsics(data, cam_ids: Optional[List[str]] = None) -> Dict[str, np.ndarray]:
    """
    按 cam_id 返回 3x3 内参字典。若只有全局 intrinsics，则为目标 cam_ids 复制同一矩阵。
    """
    result = {}
    # MVHumanNet 形式：{"intrinsics":[[...]], "dist":[]}
    if isinstance(data, dict) and "intrinsics" in data:
        mat = np.array(data["intrinsics"], dtype=float)
        if mat.shape != (3, 3) and mat.size >= 9:
            mat = mat.flatten()[:9].reshape(3, 3)
        targets = cam_ids or []
        for cid in targets:
            result[str(cid)] = mat
        if not targets:
            result["default"] = mat
        return result

    if isinstance(data, list):
        # 可能是包含 cam_id 字段的字典列表
        for item in data:
            if not isinstance(item, dict):
                continue
            cam_id = str(item.get("cam_id") or item.get("id") or item.get("name") or "")
            mat = _to_matrix(item)
            if cam_id and mat is not None:
                if mat.shape != (3, 3) and mat.size >= 9:
                    mat = mat.flatten()[:9].reshape(3, 3)
                result[cam_id] = mat
    elif isinstance(data, dict):
        for cam_id, val in data.items():
            mat = _to_matrix(val)
            if mat is not None:
                if mat.shape != (3, 3) and mat.size >= 9:
                    mat = mat.flatten()[:9].reshape(3, 3)
                result[str(cam_id)] = mat
    return result


def parse_extrinsics(data, cam_ids: Optional[List[str]] = None) -> Dict[str, np.ndarray]:
    """
    返回 cam_id->3x4 外参。MVHumanNet 的 camera_extrinsics.json 形如:
        "<a>_<b>_<camid>.png": {
            "rotation": [[...],[...],[...]],
            "translation": [...],  # world->camera
            "camera_pos": [...],   # 若无 translation 则用 -R@pos
            ...
        }
    """
    result = {}
    target_set = set(cam_ids) if cam_ids else None

    def add_entry(cid: str, entry):
        if target_set is not None and cid not in target_set:
            return
        if cid in result:
            return
        R = None
        t = None
        if isinstance(entry, dict):
            if "rotation" in entry:
                R = np.array(entry["rotation"], dtype=float)
            if "translation" in entry:
                t = np.array(entry["translation"], dtype=float)
            elif "camera_pos" in entry and R is not None:
                C = np.array(entry["camera_pos"], dtype=float)
                t = -R @ C
        mat = None
        if R is not None:
            if R.shape != (3, 3) and R.size >= 9:
                R = R.flatten()[:9].reshape(3, 3)
            if t is not None:
                t = t.reshape(3,)
                mat = np.hstack([R, t.reshape(3, 1)])
        if mat is None:
            mat = _to_matrix(entry)
        if mat is None:
            return
        if mat.shape == (4, 4):
            mat = mat[:3, :4]
        elif mat.shape == (3, 3):
            mat = np.hstack([mat, np.zeros((3, 1), dtype=float)])
        elif mat.size >= 12 and mat.shape != (3, 4):
            mat = mat.flatten()[:12].reshape(3, 4)
        if mat.shape != (3, 4):
            return
        result[str(cid)] = mat

    if isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                continue
            cam_id = str(item.get("cam_id") or item.get("id") or item.get("name") or "")
            add_entry(cam_id, item)
    elif isinstance(data, dict):
        for k, v in data.items():
            parts = str(k).split("_")
            last = parts[-1] if parts else str(k)
            cam_id = last.split(".")[0]
            add_entry(cam_id, v)
    return result


def select_uniform(items: List[str], k: int) -> List[str]:
    if len(items) <= k:
        return items
    step = (len(items) - 1) / float(k - 1)
    selected = []
    for i in range(k):
        idx = int(round(i * step))
        idx = max(0, min(idx, len(items) - 1))
        selected.append(items[idx])
    # 去重保序
    seen = set()
    deduped = []
    for x in selected:
        if x in seen:
            continue
        seen.add(x)
        deduped.append(x)
    # 去重后不足则从末尾补齐
    j = len(items) - 1
    while len(deduped) < min(k, len(items)) and j >= 0:
        if items[j] not in seen:
            deduped.append(items[j])
            seen.add(items[j])
        j -= 1
    return deduped[:k]


def list_times(cam_dir: Path) -> List[str]:
    times = []
    for img_path in sorted(cam_dir.glob("*_img.*")):
        stem = img_path.name
        if "_img." in stem:
            times.append(stem.split("_img.")[0])
    return times


def choose_timestamp(cam_dirs: List[Path]) -> Tuple[Optional[str], dict]:
    """
    返回 (common_time, per_cam_times)。
    common_time: 多相机共同存在的最早时间戳；若不存在则为 None。
    per_cam_times: 每个相机最终使用的时间戳（若有共同时间戳则使用该值，否则取各自首帧）。
    """
    per_cam_times = {}
    time_sets = []
    for d in cam_dirs:
        ts = list_times(d)
        time_sets.append(set(ts))
    common = set.intersection(*time_sets) if time_sets else set()
    common_time = sorted(common)[0] if common else None

    for d in cam_dirs:
        cid = d.name
        ts = list_times(d)
        if not ts:
            raise RuntimeError(f"No frames found in {d}")
        if common_time and common_time in ts:
            per_cam_times[cid] = common_time
        else:
            per_cam_times[cid] = ts[0]
    return common_time, per_cam_times


def build_proj_params(cam_ids: List[str], vids: List[int], intr_map: Dict[str, np.ndarray],
                      extr_map: Dict[str, np.ndarray], sub: str) -> Dict[str, dict]:
    params = {}
    for cam_id, vid in zip(cam_ids, vids):
        name = f"{sub}_{vid}"
        K_src = intr_map.get(cam_id)
        if K_src is None and "default" in intr_map:
            K_src = intr_map["default"]
        if K_src is None:
            raise KeyError(f"Missing intrinsic for cam_id={cam_id}")
        E_src = extr_map.get(cam_id)
        if E_src is None and "default" in extr_map:
            E_src = extr_map["default"]
        if E_src is None:
            raise KeyError(f"Missing extrinsic for cam_id={cam_id}")
        K = np.array(K_src, dtype=float)
        E = np.array(E_src, dtype=float)
        if K.shape != (3, 3) and K.size >= 9:
            K = K.flatten()[:9].reshape(3, 3)
        if E.shape == (4, 4):
            E = E[:3, :4]
        elif E.shape == (3, 3):
            E = np.hstack([E, np.zeros((3, 1), dtype=float)])
        elif E.shape != (3, 4) and E.size >= 12:
            E = E.flatten()[:12].reshape(3, 4)
        if E.shape != (3, 4):
            raise ValueError(f"Extrinsic for cam_id={cam_id} has invalid shape {E.shape}")
        params[name] = {
            "K": K[None],
            "R": E[:3, :3][None],
            "t": E[:3, 3][None],
        }
    return params


def copy_views(data_root: Path, out_root: Path, cam_ids: List[str], vids: List[int],
               per_cam_times: Dict[str, str], sub: str) -> None:
    img_out = out_root / "render" / "image"
    mask_out = out_root / "render" / "mask"
    img_out.mkdir(parents=True, exist_ok=True)
    mask_out.mkdir(parents=True, exist_ok=True)

    for cam_id, vid in zip(cam_ids, vids):
        time_tag = per_cam_times[cam_id]
        # 图片可能为 jpg/png，优先 jpg，再退回 png
        img_base = data_root / "images_lr" / cam_id / f"{time_tag}_img"
        mask_base = data_root / "fmask_lr" / cam_id / f"{time_tag}_img_fmask"
        for ext in [".jpg", ".png"]:
            cand = img_base.with_suffix(ext)
            if cand.exists():
                src_img = cand
                break
        else:
            raise FileNotFoundError(f"未找到图像: {img_base}(.jpg/.png)")
        for ext in [".png", ".jpg"]:
            cand = mask_base.with_suffix(ext)
            if cand.exists():
                src_mask = cand
                break
        else:
            raise FileNotFoundError(f"未找到 mask: {mask_base}(.png/.jpg)")
        dst_img = img_out / f"{sub}_{vid}.png"
        dst_mask = mask_out / f"{sub}_{vid}_mask.png"
        shutil.copyfile(src_img, dst_img)
        shutil.copyfile(src_mask, dst_mask)
        print(f"  复制相机 {cam_id} 时间 {time_tag} -> {dst_img.name}")


def make_ifs_input_from_mvhumannet(data_root: Path,
                                   out_root: Path = Path("output/ifs_input"),
                                   sub: str = "218",
                                   vids: Optional[List[int]] = None):
    vids = vids or [0, 6, 12, 18, 24, 30, 36, 42]
    data_root = Path(data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")

    intr_path = data_root / "camera_intrinsics.json"
    extr_path = data_root / "camera_extrinsics.json"
    if not intr_path.exists() or not extr_path.exists():
        raise FileNotFoundError("Missing camera_intrinsics.json or camera_extrinsics.json")

    # 先枚举相机列表，用于内参与外参的映射
    imgs_root = data_root / "images_lr"
    if not imgs_root.exists():
        raise FileNotFoundError(f"images_lr not found under {data_root}")
    cam_ids_all = sorted([d.name for d in imgs_root.iterdir() if d.is_dir()])
    if len(cam_ids_all) == 0:
        raise RuntimeError("No camera folders found in images_lr")
    cam_ids_sel = select_uniform(cam_ids_all, min(len(vids), len(cam_ids_all)))
    print(f"选中的相机: {cam_ids_sel}")

    intr_map = parse_intrinsics(_read_json(intr_path), cam_ids_sel)
    extr_map = parse_extrinsics(_read_json(extr_path), cam_ids_sel)
    print(f"已读取内参 {len(intr_map)} 个，相机外参 {len(extr_map)} 个。")

    cam_dirs = [imgs_root / cid for cid in cam_ids_sel]
    common_time, per_cam_times = choose_timestamp(cam_dirs)
    if common_time:
        print(f"使用公共时间戳: {common_time}")
    else:
        print("无公共时间戳，逐相机使用首帧。")

    copy_views(data_root, out_root, cam_ids_sel, vids[:len(cam_ids_sel)], per_cam_times, sub)

    params = build_proj_params(cam_ids_sel, vids[:len(cam_ids_sel)], intr_map, extr_map, sub)
    proj_path = out_root / "render" / "ProjParams.pkl"
    proj_path.parent.mkdir(parents=True, exist_ok=True)
    # 若已有文件，先读取再追加/覆盖对应键
    merged = {}
    if proj_path.exists():
        try:
            with open(proj_path, "rb") as f:
                merged = pickle.load(f)
        except Exception:
            merged = {}
    merged.update(params)
    with open(proj_path, "wb") as f:
        pickle.dump(merged, f)
    print(f"已写入 ProjParams.pkl，共 {len(merged)} 条，路径: {proj_path}")


def sort_views_by_ex(sub: str = "1218"):
    """
    main 运行后视角顺序可能是乱序的。
    读取 ProjParams.pkl 中主体 sub 的外参，按相机中心在 xy 平面的方位角排序，
    并重命名 vid 为 [0,6,12,18,24,30,36,42]。
    """
    target_vids = [0, 6, 12, 18, 24, 30, 36, 42]
    render_root = Path("output/ifs_input/render")
    proj_path = render_root / "ProjParams.pkl"
    image_dir = render_root / "image"
    mask_dir = render_root / "mask"

    if not proj_path.exists():
        raise FileNotFoundError(f"未找到 {proj_path}")

    with open(proj_path, "rb") as f:
        params = pickle.load(f)

    cams = []
    for name, cam in params.items():
        if not name.startswith(f"{sub}_"):
            continue
        R = np.array(cam["R"])
        t = np.array(cam["t"])
        R3 = R[0] if R.ndim == 3 else R
        t3 = t[0] if t.ndim == 2 else t
        center = -R3.T @ t3  # world->cam 外参下的相机中心
        angle = np.arctan2(center[1], center[0])
        cams.append((name, angle, cam))

    if not cams:
        raise RuntimeError(f"ProjParams 中没有主体 {sub} 的相机条目")

    cams.sort(key=lambda x: x[1])
    if len(cams) != len(target_vids):
        print(f"[警告] 主体 {sub} 相机数 {len(cams)} 与目标 vid 数 {len(target_vids)} 不一致，将按最小数量重排。")
    use_n = min(len(cams), len(target_vids))

    new_params = dict(params)
    for name, _, _ in cams[:use_n]:
        new_params.pop(name, None)

    # 为避免 old/new 同名导致覆盖，先拷贝到临时目录，再整体替换
    tmp_img_dir = render_root / "image_tmp_sort"
    tmp_mask_dir = render_root / "mask_tmp_sort"
    tmp_img_dir.mkdir(exist_ok=True)
    tmp_mask_dir.mkdir(exist_ok=True)

    for idx in range(use_n):
        old_name, _, cam = cams[idx]
        new_name = f"{sub}_{target_vids[idx]}"
        new_params[new_name] = cam

        old_img = image_dir / f"{old_name}.png"
        old_mask = mask_dir / f"{old_name}_mask.png"
        tmp_img = tmp_img_dir / f"{new_name}.png"
        tmp_mask = tmp_mask_dir / f"{new_name}_mask.png"
        if old_img.exists():
            shutil.copyfile(old_img, tmp_img)
        if old_mask.exists():
            shutil.copyfile(old_mask, tmp_mask)
        print(f"重命名视角 {old_name} -> {new_name}")

    # 将临时文件移动到最终位置（覆盖同名文件）
    for p in tmp_img_dir.glob("*.png"):
        dst = image_dir / p.name
        shutil.move(str(p), dst)
    for p in tmp_mask_dir.glob("*.png"):
        dst = mask_dir / p.name
        shutil.move(str(p), dst)
    try:
        tmp_img_dir.rmdir()
        tmp_mask_dir.rmdir()
    except Exception:
        pass

    with open(proj_path, "wb") as f:
        pickle.dump(new_params, f)
    print(f"完成外参排序并重命名，共 {len(new_params)} 条，已更新 {proj_path}")


def recompute_ex(sub_cam: str = "1218"):
    """
    对主体 sub_cam 的 SMPLX 与外参做数值调整：
      1) 将 ifs_input/smplx/{sub_cam}/mesh_smplx.obj 绕 x 轴 +90°，使旧 z 轴变为新 y 轴。
      2) 将旋转后的 mesh 居中到原点，并等比缩放，使 bbox 最大边长为 1.2。
      3) 点变换矩阵 M（旧->新），其逆作用到 ProjParams.pkl 中主体 sub_cam 的外参：E_new = E_old @ M_inv。
         mesh 和外参同时变换后投影保持一致。
    """
    mesh_path = Path(f"output/ifs_input/smplx/{sub_cam}/mesh_smplx.obj")
    proj_path = Path("output/ifs_input/render/ProjParams.pkl")
    target_size = 1.2

    if not mesh_path.exists():
        raise FileNotFoundError(f"未找到 SMPLX 网格: {mesh_path}")
    if not proj_path.exists():
        raise FileNotFoundError(f"未找到 ProjParams.pkl: {proj_path}")

    mesh = trimesh.load(mesh_path, process=False)
    V = mesh.vertices.copy()

    theta = np.pi / 2.0
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(theta), -np.sin(theta)],
                   [0, np.sin(theta),  np.cos(theta)]], dtype=float)
    V_rot = (Rx @ V.T).T

    mins = V_rot.min(axis=0)
    maxs = V_rot.max(axis=0)
    center = (mins + maxs) / 2.0
    V_center = V_rot - center
    cur_size = (maxs - mins).max()
    if cur_size < 1e-8:
        raise RuntimeError("SMPLX 网格尺寸过小，无法缩放")
    scale = target_size / cur_size

    A = scale * Rx
    t = -scale * center

    M = np.eye(4, dtype=float)
    M[:3, :3] = A
    M[:3, 3] = t
    M_inv = np.linalg.inv(M)

    hom = np.hstack([V, np.ones((V.shape[0], 1))])
    mesh.vertices = (M @ hom.T).T[:, :3]
    mesh.export(mesh_path)
    print(f"已更新 mesh 至 {mesh_path}")

    with open(proj_path, "rb") as f:
        params = pickle.load(f)
    updated = dict(params)

    for name, cam in params.items():
        if not name.startswith(f"{sub_cam}_"):
            continue
        R = np.array(cam["R"])
        tvec = np.array(cam["t"])
        R3 = R[0] if R.ndim == 3 else R
        t3 = tvec[0] if tvec.ndim == 2 else tvec

        E4 = np.eye(4, dtype=float)
        E4[:3, :3] = R3
        E4[:3, 3] = t3
        E_new = E4 @ M_inv

        R_new = E_new[:3, :3]
        t_new = E_new[:3, 3]

        updated[name] = {
            "K": cam["K"],
            "R": R_new[None] if R.ndim == 3 else R_new,
            "t": t_new[None] if tvec.ndim == 2 else t_new
        }
        print(f"更新外参: {name}")

    with open(proj_path, "wb") as f:
        pickle.dump(updated, f)
    print(f"已写回更新后的 ProjParams.pkl（共 {len(updated)} 条）")


def recompute_in(sub_cam: str = "1218"):
    """
    对主体 sub_cam 的多视角图片和内参进行居中裁剪与主点更新：
      - 图片位于 output/ifs_input/render/image/{sub_cam}_{vid}.png，分辨率为 a*1024(a>1024)。
      - 居中裁剪为 1024x1024，主点 (cx, cy) 需减去裁剪偏移，fx, fy 保持不变。
      - 内参存储在 ProjParams.pkl 中，同步更新对应条目。
    """
    target_w = target_h = 1024
    img_dir = Path("output/ifs_input/render/image")
    proj_path = Path("output/ifs_input/render/ProjParams.pkl")

    if not proj_path.exists():
        raise FileNotFoundError(f"未找到 ProjParams.pkl: {proj_path}")

    with open(proj_path, "rb") as f:
        params = pickle.load(f)

    updated = dict(params)
    for name, cam in params.items():
        if not name.startswith(f"{sub_cam}_"):
            continue
        img_path = img_dir / f"{name}.png"
        if not img_path.exists():
            print(f"[警告] 未找到图像 {img_path}，跳过。")
            continue
        img = Image.open(img_path)
        w, h = img.size
        if w == target_w and h == target_h:
            print(f"{name} 已是 {target_w}x{target_h}，跳过裁剪。")
            continue

        left = (w - target_w) / 2.0
        top = (h - target_h) / 2.0
        right = left + target_w
        bottom = top + target_h

        img_cropped = img.crop((left, top, right, bottom))
        img_cropped.save(img_path)

        K = np.array(cam["K"])
        K0 = K[0] if K.ndim == 3 else K
        K0[0, :] = K0[0, :] * 0.5
        K0[1, :] = K0[1, :] * 0.5
        K_new = K0.copy()

        K_new[0, 2] = K0[0, 2] - left
        K_new[1, 2] = K0[1, 2] - top

        updated[name] = {
            "K": K_new[None] if K.ndim == 3 else K_new,
            "R": cam["R"],
            "t": cam["t"]
        }
        print(f"{name}: 裁剪 {w}x{h} -> {target_w}x{target_h}，新主点 ({K_new[0,2]:.2f},{K_new[1,2]:.2f})")

    with open(proj_path, "wb") as f:
        pickle.dump(updated, f)
    print(f"完成裁剪与内参更新，写回 {proj_path}")


def check(sub: str = "1218"):
    """
    检查主体 sub 的相机内外参：将 SMPLX 网格顶点投影到 8 个视角，绘制落在图像平面的点，存到 output/overlays/sub。
    """
    mesh_path = Path(f"output/ifs_input/smplx/{sub}/mesh_smplx.obj")
    proj_path = Path("output/ifs_input/render/ProjParams.pkl")
    img_dir = Path("output/ifs_input/render/image")
    out_dir = Path("output/overlays") / sub
    out_dir.mkdir(parents=True, exist_ok=True)

    if not mesh_path.exists():
        raise FileNotFoundError(f"未找到 mesh: {mesh_path}")
    if not proj_path.exists():
        raise FileNotFoundError(f"未找到 ProjParams.pkl: {proj_path}")

    pts = np.array(trimesh.load(mesh_path, process=False).vertices)

    with open(proj_path, "rb") as f:
        params = pickle.load(f)

    names = sorted([k for k in params.keys() if k.startswith(f"{sub}_")])
    if not names:
        raise RuntimeError(f"ProjParams 中没有主体 {sub} 的相机条目")

    for name in names:
        cam = params[name]
        K = np.array(cam["K"])
        R = np.array(cam["R"])
        t = np.array(cam["t"])
        K0 = K[0] if K.ndim == 3 else K
        R0 = R[0] if R.ndim == 3 else R
        t0 = t[0] if t.ndim == 2 else t

        img_path = img_dir / f"{name}.png"
        if not img_path.exists():
            print(f"[警告] 未找到图像 {img_path}，跳过。")
            continue
        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        Xc = pts @ R0.T + t0  # world->camera
        z = Xc[:, 2]
        valid = z > 1e-6
        uvh = (K0 @ Xc.T).T
        u = uvh[:, 0] / uvh[:, 2]
        v = uvh[:, 1] / uvh[:, 2]

        ui = np.round(u).astype(int)
        vi = np.round(v).astype(int)
        inside = valid & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        ui = ui[inside]
        vi = vi[inside]

        arr = np.array(img)
        for x, y in zip(ui, vi):
            cv2.circle(arr, (int(x), int(y)), 2, (0, 0, 255), -1, lineType=cv2.LINE_AA)
        out_path = out_dir / f"{name}.png"
        Image.fromarray(arr).save(out_path)
        print(f"{name}: 投影 {len(ui)} 点 -> {out_path}")


def scale_smplx_mesh(sub: str = "1218"):
    """
    读取 output/ifs_input/smplx/{sub}/mesh_smplx.obj，将其顶点 *1000/1.53846 后原地存储。
    """
    mesh_path = Path(f"output/ifs_input/smplx/{sub}/mesh_smplx.obj")
    if not mesh_path.exists():
        raise FileNotFoundError(f"未找到 mesh: {mesh_path}")
    mesh = trimesh.load(mesh_path, process=False)
    mesh.vertices = mesh.vertices * 1000.0 / 1.53846
    mesh.export(mesh_path)
    print(f"已缩放并保存 mesh 至 {mesh_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert MVHumanNet sample to IFS input format.")
    parser.add_argument("--data_root", default="E:\\下载项\\100021\\100021", help="Path to MVHumanNet subject root (contains images_lr etc).")
    parser.add_argument("--out_root", default="output/ifs_input", help="Output root for IFS data.")
    parser.add_argument("--sub", default="1219", help="Subject name prefix in output file names.")
    parser.add_argument("--vids", default="0,6,12,18,24,30,36,42", help="Comma-separated vid indices to assign to selected cameras (order matched).")
    args = parser.parse_args()

    vids = [int(x) for x in args.vids.split(",") if x.strip() != ""]
    make_ifs_input_from_mvhumannet(Path(args.data_root), Path(args.out_root), args.sub, vids)
    return args, vids


if __name__ == "__main__":
    args, _ = main()
    scale_smplx_mesh(args.sub)
    sort_views_by_ex(args.sub)
    recompute_ex(args.sub)
    recompute_in(args.sub)
    check(args.sub)
