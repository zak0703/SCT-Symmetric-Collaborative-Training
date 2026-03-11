import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from sklearn.metrics import mean_squared_error
import math
import matplotlib.pyplot as plt
import os

# ===================== 数据集类 =====================
class TempDataset(Dataset):
    def __init__(self, data, seq_len=24):
        self.seq_len = seq_len
        self.X, self.y_future, self.y_set = self.create_sequences(data)

    def create_sequences(self, data):
        X, y_future, y_set = [], [], []
        for i in range(len(data) - self.seq_len - 4):
            # 输入: 小时 + X1~X5 (6列，不包含Y)
            seq_x = data[i:i+self.seq_len, 0:6]  # shape (seq_len, 6)
            # 输出1: 四小时后室内温度 (Y 在最后一列)
            target_future = data[i+self.seq_len+4-1, -1]
            # 输出2: 当前设定温度 (X3 在第3列，下标2)，这里取训练样本最后时刻的设定温度作为标签
            target_set = data[i+self.seq_len-1, 2]
            X.append(seq_x)
            y_future.append(target_future)
            y_set.append(target_set)
        return np.array(X), np.array(y_future), np.array(y_set)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (torch.tensor(self.X[idx], dtype=torch.float32),
                torch.tensor(self.y_future[idx], dtype=torch.float32),
                torch.tensor(self.y_set[idx], dtype=torch.float32))


# ===================== 模型 =====================
class TransformerModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_heads=4, num_layers=2):
        super(TransformerModel, self).__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x: (B, seq_len, input_dim)
        x = self.input_proj(x)           # -> (B, seq_len, hidden_dim)
        x = self.transformer(x)         # -> (B, seq_len, hidden_dim)
        x = x[:, -1, :]                 # 取最后时间步 (B, hidden_dim)
        return self.fc(x).squeeze()     # (B,)


class GRUModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2):
        super(GRUModel, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x: (B, seq_len, input_dim)
        out, _ = self.gru(x)
        out = out[:, -1, :]  # (B, hidden_dim)
        return self.fc(out).squeeze()  # (B,)


class Discriminator(nn.Module):
    """
    判别器：输入为 (序列 X flattened, 候选 y scalar) -> 输出 logit
    我们简单把序列展开或做时间池化再与 y 连接
    """
    def __init__(self, seq_len, feat_dim, hidden_dim=128):
        super(Discriminator, self).__init__()
        in_dim = feat_dim * seq_len + 1  # flatten seq + y
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.ReLU(),
            nn.Linear(hidden_dim//2, 1)  # 输出 logit
        )

    def forward(self, x_seq, y_val):
        # x_seq: (B, seq_len, feat_dim), y_val: (B,) or (B,1)
        B = x_seq.shape[0]
        flat = x_seq.reshape(B, -1)  # (B, seq_len*feat_dim)
        if y_val.dim() == 1:
            y_val = y_val.unsqueeze(1)
        inp = torch.cat([flat, y_val], dim=1)
        return self.net(inp).squeeze()  # (B,)


# ===================== 工具函数（可视化 / 反归一化） =====================
def inverse_transform(values, mean, std):
    return values * std + mean

def plot_predictions(trues, preds, title, ylabel, num_points=200):
    plt.figure(figsize=(10, 5))
    plt.plot(trues[:num_points], label="真实值", marker="o", markersize=3, linestyle="-")
    plt.plot(preds[:num_points], label="预测值", marker="x", markersize=3, linestyle="--")
    plt.title(title)
    plt.xlabel("样本序号")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def scatter_plot(trues, preds, title, xlabel, ylabel):
    plt.figure(figsize=(6, 6))
    plt.scatter(trues, preds, alpha=0.6)
    max_val = max(max(trues), max(preds))
    min_val = min(min(trues), min(preds))
    plt.plot([min_val, max_val], [min_val, max_val], "r--")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ===================== 训练（含对抗步骤） =====================
def train_adversarial(train_loader, val_loader,
                      generator, set_predictor, discriminator,
                      opt_G, opt_S, opt_D,
                      mse_loss, bce_loss,
                      device, epochs=50,
                      adv_weight=0.1, early_stop_patience=5):
    best_val = float('inf')
    wait = 0

    for epoch in range(epochs):
        generator.train()
        set_predictor.train()
        discriminator.train()

        train_loss_accum = 0.0
        d_loss_accum = 0.0
        for X, y_future, y_set in train_loader:
            X = X.to(device)                     # (B, seq_len, 6)
            y_future = y_future.to(device)       # (B,)
            y_set = y_set.to(device)             # (B,)

            B, seq_len, feat = X.shape

            # ---- 1) GRU 预测 setpoint（可被用于 Transformer） ----
            # 我们先用原始 X（不包含额外 set_pred）让 GRU 预测 set_pred
            set_pred = set_predictor(X)  # (B,)

            # 将 set_pred 扩展为序列特征并拼接到每个时间步 (把它作为额外的第7维)
            set_pred_seq = set_pred.unsqueeze(1).repeat(1, seq_len).unsqueeze(2)  # (B, seq_len, 1)
            X_with_set = torch.cat([X, set_pred_seq], dim=2)  # (B, seq_len, feat+1) -> feat+1 = 7

            # ---- 2) Generator（Transformer）基于包含 set_pred 的输入预测未来温度 ----
            y_pred = generator(X_with_set)  # (B,)

            # -------------------
            # ---- 3) 更新判别器 D ----
            # 判别器试图区分真实 y_future (label=1) 和 假的 y_pred (label=0)
            # 使用 detach() 防止梯度回传到 generator
            opt_D.zero_grad()
            logits_real = discriminator(X, y_future)       # use original X (without predicted set) for D inputs
            logits_fake = discriminator(X, y_pred.detach())
            labels_real = torch.ones_like(logits_real, device=device)
            labels_fake = torch.zeros_like(logits_fake, device=device)
            loss_D = (bce_loss(logits_real, labels_real) + bce_loss(logits_fake, labels_fake)) * 0.5
            loss_D.backward()
            opt_D.step()

            d_loss_accum += loss_D.item()

            # -------------------
            # ---- 4) 更新 Generator (G) 和 Set Predictor (S) ----
            # G 希望两件事：1) MSE 最小化 2) 欺骗判别器（让 D 判定 y_pred 为真实）
            # S 惟一的监督来自 MSE(set_pred, y_set)（并且间接从 G 的 loss 接收梯度）
            opt_G.zero_grad()
            opt_S.zero_grad()

            # MSE losses
            loss_G_mse = mse_loss(y_pred, y_future)
            loss_S_mse = mse_loss(set_pred, y_set)

            # Adversarial loss: 使得 discriminator 判断 y_pred 为真实 -> label = 1
            logits_fake_for_G = discriminator(X, y_pred)
            adv_loss = bce_loss(logits_fake_for_G, torch.ones_like(logits_fake_for_G, device=device))

            total_GS_loss = loss_G_mse + loss_S_mse + adv_weight * adv_loss
            total_GS_loss.backward()
            opt_G.step()
            opt_S.step()

            train_loss_accum += total_GS_loss.item()

        # ---- 验证阶段 (计算 val loss: MSE_G + MSE_S) ----
        generator.eval()
        set_predictor.eval()
        discriminator.eval()
        val_loss = 0.0
        with torch.no_grad():
            for Xv, y_fv, y_sv in val_loader:
                Xv = Xv.to(device)
                y_fv = y_fv.to(device)
                y_sv = y_sv.to(device)

                set_pred_v = set_predictor(Xv)
                set_pred_seq_v = set_pred_v.unsqueeze(1).repeat(1, Xv.shape[1]).unsqueeze(2)
                Xv_with_set = torch.cat([Xv, set_pred_seq_v], dim=2)
                y_pred_v = generator(Xv_with_set)

                val_loss += mse_loss(y_pred_v, y_fv).item() + mse_loss(set_pred_v, y_sv).item()

        avg_train_loss = train_loss_accum / len(train_loader)
        avg_d_loss = d_loss_accum / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)

        print(f"Epoch {epoch+1}/{epochs}  TrainLoss={avg_train_loss:.6f}  Dloss={avg_d_loss:.6f}  ValLoss={avg_val_loss:.6f}")

        # 早停与保存
        if avg_val_loss < best_val:
            best_val = avg_val_loss
            wait = 0
            # 保存模型
            torch.save(generator.state_dict(), "best_generator.pth")
            torch.save(set_predictor.state_dict(), "best_set_predictor.pth")
            torch.save(discriminator.state_dict(), "best_discriminator.pth")
        else:
            wait += 1
            if wait >= early_stop_patience:
                print("Early stopping.")
                break


# ===================== 主程序 =====================
if __name__ == "__main__":
    # ============ 设置 ============
    file_path = "D:\pythonprogram\GANPrediction\data\set1.xlsx"  # 修改为你的路径
    seq_len = 24
    batch_size = 32
    epochs = 50
    adv_weight = 0.2   # 对抗损失权重，调参项
    lr_G = 1e-3
    lr_S = 1e-3
    lr_D = 1e-3
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("./models", exist_ok=True)

    # ============ 1. 读取数据 ============
    df = pd.read_excel(file_path)
    data = df.values.astype(float)  # 假设列顺序: 小时, X1, X2, X3, X4, X5, Y

    # ============ 2. 归一化 & 保存 mean/std 用于反归一化 ============
    data_mean = data.mean(axis=0)
    data_std = data.std(axis=0)
    data_norm = (data - data_mean) / data_std

    # ============ 3. 数据集与 DataLoader ============
    dataset = TempDataset(data_norm, seq_len=seq_len)
    train_size = int(0.7 * len(dataset))
    val_size = int(0.15 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    train_set, val_set, test_set = torch.utils.data.random_split(dataset, [train_size, val_size, test_size])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    # ============ 4. 模型初始化 ============
    input_feat = 6        # 初始输入特征数：小时 + X1..X5
    input_dim_G = input_feat + 1  # Generator 接受 GRU 预测的 set_pred 作为额外特征 -> 7
    generator = TransformerModel(input_dim=input_dim_G).to(device)
    set_predictor = GRUModel(input_dim=input_feat).to(device)
    discriminator = Discriminator(seq_len=seq_len, feat_dim=input_feat).to(device)

    # ============ 5. 优化器与损失 ============
    opt_G = Adam(generator.parameters(), lr=lr_G)
    opt_S = Adam(set_predictor.parameters(), lr=lr_S)
    opt_D = Adam(discriminator.parameters(), lr=lr_D)
    mse_loss = nn.MSELoss()
    bce_loss = nn.BCEWithLogitsLoss()

    # ============ 6. 对抗训练 ============
    train_adversarial(train_loader, val_loader,
                      generator, set_predictor, discriminator,
                      opt_G, opt_S, opt_D,
                      mse_loss, bce_loss,
                      device, epochs=epochs, adv_weight=adv_weight, early_stop_patience=7)

    # ============ 7. 测试并反归一化结果 ============
    # 加载最佳模型
    generator.load_state_dict(torch.load("best_generator.pth"))
    set_predictor.load_state_dict(torch.load("best_set_predictor.pth"))
    generator.eval()
    set_predictor.eval()

    preds_future, preds_set = [], []
    trues_future, trues_set = [], []

    with torch.no_grad():
        for X, y_f, y_s in test_loader:
            X = X.to(device)
            y_f = y_f.to(device)
            y_s = y_s.to(device)

            set_pred = set_predictor(X)                        # (B,)
            set_pred_seq = set_pred.unsqueeze(1).repeat(1, X.shape[1]).unsqueeze(2)
            X_with_set = torch.cat([X, set_pred_seq], dim=2)
            y_pred = generator(X_with_set)

            preds_future.extend(y_pred.cpu().numpy())
            preds_set.extend(set_pred.cpu().numpy())
            trues_future.extend(y_f.cpu().numpy())
            trues_set.extend(y_s.cpu().numpy())

    preds_future = np.array(preds_future)
    preds_set = np.array(preds_set)
    trues_future = np.array(trues_future)
    trues_set = np.array(trues_set)

    # 反归一化（Y 在最后一列； X3 在 index 2）
    preds_future_real = inverse_transform(preds_future, data_mean[-1], data_std[-1])
    trues_future_real = inverse_transform(trues_future, data_mean[-1], data_std[-1])
    preds_set_real = inverse_transform(preds_set, data_mean[2], data_std[2])
    trues_set_real = inverse_transform(trues_set, data_mean[2], data_std[2])

    # ============ 8. 评价指标 ============
    rmse_future = math.sqrt(mean_squared_error(trues_future_real, preds_future_real))
    rmse_set = math.sqrt(mean_squared_error(trues_set_real, preds_set_real))
    print(f"Test RMSE (四小时后室内温度): {rmse_future:.4f}")
    print(f"Test RMSE (当前设定温度): {rmse_set:.4f}")

    # ============ 9. 可视化 ============
    plot_predictions(trues_future_real, preds_future_real, title="四小时后室内温度预测", ylabel="温度 (°C)")
    plot_predictions(trues_set_real, preds_set_real, title="当前设定温度预测", ylabel="温度 (°C)")
    scatter_plot(trues_future_real, preds_future_real,
                 title="四小时后室内温度: 真实 vs 预测", xlabel="真实值 (°C)", ylabel="预测值 (°C)")
    scatter_plot(trues_set_real, preds_set_real,
                 title="当前设定温度: 真实 vs 预测", xlabel="真实值 (°C)", ylabel="预测值 (°C)")
