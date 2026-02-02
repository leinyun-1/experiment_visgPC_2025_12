def turn_cam_from_txt_to_pkl(base_dir='output/ifs_input'):
    """
    cam目录下有 N 视角、共 2N 个txt文件：
    *_intrinsic.txt  and  *_extrinsic.txt
    
    读取并存储到 base_dir/ProjParams.pkl 中。
    存储格式为：
        dict[name]['K'] = intrinsic[None]
        dict[name]['R'] = extrinsic[:3, :3][None]
        dict[name]['t'] = extrinsic[:, 3][None]
    """
    base_path = Path(base_dir)
    cam_dir = base_path / 'cam'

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
