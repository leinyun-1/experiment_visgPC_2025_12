import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import os

'''
目标分布是一群落在字母A上的二维点，现在要训练一个速度场模型，使得从二维正态分布出发，经过若干步denoise后，能够收敛到目标分布。
使用 flow matching 进行训练，在目标分布中采集10000个点，作为训练数据。训练 500 epoch。
训练完成后，进行推理，从纯噪声出发，经过若干步denoise后，能够收敛到目标分布。
绘制目标分布、起点 vs 终点、轨迹等图像。
'''

# ===================== 1. 生成字母 A 的目标分布 =====================

def point_to_segment_dist(points, a, b):
    """
    计算点到线段 ab 的最小距离
    points: [N, 2]
    a, b: [2]
    """
    ap = points - a
    ab = b - a
    ab2 = (ab * ab).sum()
    t = (ap * ab).sum(dim=1) / ab2
    t = t.clamp(0.0, 1.0)
    proj = a + t.unsqueeze(1) * ab
    return (points - proj).norm(dim=1)


def sample_A_shape(n_samples, width=0.1, device="cpu"):
    """
    在 [-1,1]^2 里，用几条粗线段构造一个 'A' 字母轮廓
    width: 笔画宽度（总宽度），这里用的是“半宽 = width/2”的距离阈值
    """
    collected = []
    half_w = width / 2.0
    batch = n_samples * 10  # 每轮最多生成这么多，够用就截断

    while len(collected) < n_samples:
        # 均匀在 [-1,1]^2 采样
        pts = torch.empty(batch, 2, device=device).uniform_(-1.0, 1.0)

        # 定义三条线段（左边、右边、横杠）
        # 左斜线: (-0.8,-0.9) -> (0,0.9)
        a1 = pts.new_tensor([-0.8, -0.9])
        b1 = pts.new_tensor([0.0, 0.9])
        d1 = point_to_segment_dist(pts, a1, b1)

        # 右斜线: (0.8,-0.9) -> (0,0.9)
        a2 = pts.new_tensor([0.8, -0.9])
        b2 = pts.new_tensor([0.0, 0.9])
        d2 = point_to_segment_dist(pts, a2, b2)

        # 横杠: (-0.4,0) -> (0.4,0)
        a3 = pts.new_tensor([-0.4, 0.0])
        b3 = pts.new_tensor([0.4, 0.0])
        d3 = point_to_segment_dist(pts, a3, b3)

        mask = (d1 < half_w) | (d2 < half_w) | (d3 < half_w)
        chosen = pts[mask]
        collected.append(chosen)

        # 防止死循环
        if sum(x.shape[0] for x in collected) > 5 * n_samples:
            break

    data = torch.cat(collected, dim=0)
    if data.shape[0] > n_samples:
        data = data[:n_samples]
    return data


# ===================== 2. 定义 MLP 速度场模型 =====================

class VelocityMLP(nn.Module):
    """
    输入: x_t (2 维) + t (1 维标量) => 共 3 维
    输出: v(x_t, t) (2 维)
    5 层 MLP: 这里理解成 5 个隐层（你也可以改成 5 个 Linear+激活）
    """
    def __init__(self, hidden_dim=128, n_layers=5):
        super().__init__()
        layers = []
        in_dim = 3  # x(2) + t(1)

        for i in range(n_layers):
            layers.append(nn.Linear(in_dim if i == 0 else hidden_dim, hidden_dim))
            layers.append(nn.ReLU())

        layers.append(nn.Linear(hidden_dim, 2))  # 输出速度 (vx, vy)
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        # x: [B, 2], t: [B] 或 [B,1]
        if t.dim() == 1:
            t = t.unsqueeze(1)
        inp = torch.cat([x, t], dim=1)  # [B, 3]
        return self.net(inp)


# ===================== 3. 训练 flow matching 模型 =====================

def train_flow_matching():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # 目标分布：字母 A 上的 10000 个点
    n_data = 10000
    data = sample_A_shape(n_data, width=0.1, device=device)

    # 模型
    model = VelocityMLP(hidden_dim=128, n_layers=5).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # 超参数
    epochs = 500
    batch_size = 1024
    steps_per_epoch = 20  # 每个 epoch 做多少次 batch 更新

    model.train()
    for epoch in range(1, epochs + 1):
        for _ in range(steps_per_epoch):
            # x1 从数据分布中采样
            idx = torch.randint(0, n_data, (batch_size,), device=device)
            x1 = data[idx]  # [B,2]

            # z 从高斯噪声采样
            z = torch.randn(batch_size, 2, device=device)  # [B,2]

            # t 从 [0,1] 均匀采样
            t = torch.rand(batch_size, 1, device=device)   # [B,1]

            # 线性插值得到 x_t
            x_t = (1.0 - t) * z + t * x1  # [B,2]

            # 目标速度（rectified flow）：v* = x1 - z
            v_target = x1 - z  # [B,2]

            # 模型预测速度
            v_pred = model(x_t, t.squeeze(1))  # [B,2]

            loss = (v_pred - v_target).pow(2).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if epoch % 50 == 0 or epoch == 1:
            print(f"Epoch {epoch}/{epochs}, loss={loss.item():.6f}")

    return model, data


# ===================== 4. 推理：从噪声流到 A 形分布，并记录轨迹 =====================

def sample_and_plot(model, data):
    device = next(model.parameters()).device
    model.eval()

    # 1000 个初始噪声点
    n_samples = 1000
    with torch.no_grad():
        z0 = torch.randn(n_samples, 2, device=device)
        x = z0.clone()

        n_steps = 50
        dt = 1.0 / n_steps

        # 记录轨迹: [T+1, N, 2]
        traj = [x.cpu().numpy()]
        for i in range(n_steps):
            t_val = i / n_steps
            t = torch.full((n_samples,), t_val, device=device)
            v = model(x, t)  # [N,2]
            x = x + dt * v
            traj.append(x.cpu().numpy())

        traj = np.stack(traj, axis=0)   # [T+1, N, 2]
        x_final = traj[-1]              # 最终位置
        z0_np = z0.cpu().numpy()
        data_np = data.cpu().numpy()

    os.makedirs("output/toy_diffusion", exist_ok=True)

    # ---------- 图 1：目标分布 ----------
    plt.figure(figsize=(5, 5))
    plt.scatter(data_np[:, 0], data_np[:, 1], s=1, alpha=0.5, label="data(A-shape)")
    plt.title("Target data distribution (A shape)")
    plt.axis("equal")
    plt.legend()
    plt.savefig("output/toy_diffusion/toy_diffusion_target.png", dpi=200, bbox_inches="tight")
    plt.close()

    # ---------- 图 2：起点 vs 终点 ----------
    plt.figure(figsize=(6, 6))
    plt.scatter(z0_np[:, 0], z0_np[:, 1], s=10, alpha=0.6, label="start (noise)")
    plt.scatter(x_final[:, 0], x_final[:, 1], s=10, alpha=0.8, label="final (flowed)")
    # 背景叠加真实数据
    #plt.scatter(data_np[:, 0], data_np[:, 1], s=1, alpha=0.15, label="data") 
    plt.title("Start vs Final positions")
    plt.axis("equal")
    plt.legend()
    plt.savefig("output/toy_diffusion/toy_diffusion_start_final.png", dpi=200, bbox_inches="tight")
    plt.close()

    # ---------- 图 3：轨迹 ----------
    plt.figure(figsize=(6, 6))
    # 为了不太乱，只画前 100 条轨迹
    max_traj = min(100, n_samples)
    for i in range(max_traj):
        plt.plot(traj[:, i, 0], traj[:, i, 1], linewidth=0.6, alpha=0.7)
    plt.scatter(data_np[:, 0], data_np[:, 1], s=1, alpha=0.1, label="data")
    plt.title("Trajectories of samples (first 100)")
    plt.axis("equal")
    plt.legend()
    plt.savefig("output/toy_diffusion/toy_diffusion_traj.png", dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    model, data = train_flow_matching()
    sample_and_plot(model, data)
