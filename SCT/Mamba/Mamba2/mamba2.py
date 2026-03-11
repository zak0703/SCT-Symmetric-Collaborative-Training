import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from sklearn.metrics import mean_absolute_error, mean_squared_error
import math
import matplotlib.pyplot as plt
import os

# ===================== 1. 数据集类 (与您保持一致) =====================
class TempDataset(Dataset):
    def __init__(self, data, seq_len=24):
        self.seq_len = seq_len
        self.X, self.y_future, self.y_set = self.create_sequences(data)

    def create_sequences(self, data):
        X, y_future, y_set = [], [], []
        # 确保索引不越界
        for i in range(len(data) - self.seq_len - 4):
            seq_x = data[i:i + self.seq_len, 0:6]
            # 目标是未来4小时后的室内温度 Y
            target_future = data[i + self.seq_len + 4 - 1, 6] 
            # 对应的设定温度是当前序列最后一个时间点的设定温度 X2
            target_set = data[i + self.seq_len - 1, 2] 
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

# ===================== 2. Mamba-like 基线模型定义 =====================

class MambaLikeBlock(nn.Module):
    """
    Mamba 架构的简化实现。
    它包含 Mamba 的关键组件：
    1. 输入依赖的门控 (Gated MLP 风格)
    2. 局部上下文 (1D 卷积)
    3. 长程依赖 (用 GRU 替换 S6-SSM 以实现自包含)
    """
    def __init__(self, d_model, d_inner=None, kernel_size=3, dropout=0.1):
        super().__init__()
        if d_inner is None:
            d_inner = d_model * 2  # 内部扩展因子
        
        # 1. 输入投射, 扩展维度并为 x 和 z 准备
        self.in_proj = nn.Linear(d_model, d_inner * 2)
        
        # 2. 局部上下文的 1D 卷积 (深度卷积)
        self.conv1d = nn.Conv1d(
            in_channels=d_inner,
            out_channels=d_inner,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_inner # 深度卷积
        )
        
        self.act = nn.SiLU() # Mamba 使用 SiLU (Swish)
        
        # --- 3. 核心：长程依赖 (SSM) ---
        # 真正的 Mamba 使用 S6 (Selective SSM)，这需要一个复杂的自定义库。
        # 我们用一个标准的 GRU 来替代它，以保持此脚本的独立性。
        # 这在架构上是相似的 (都是一种循环状态)。
        self.ssm_replacement = nn.GRU(
            input_size=d_inner,
            hidden_size=d_inner,
            num_layers=1,
            batch_first=True
        )
        # ---
        
        # 4. 输出投射
        self.out_proj = nn.Linear(d_inner, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, L, D) = (batch_size, seq_len, d_model)
        residual = x
        
        # 1. 输入投射
        # xz: (B, L, 2*E) E = d_inner
        xz = self.in_proj(x)
        
        # 2. 分割为 x 和 z
        # x_conv: (B, L, E), z: (B, L, E)
        x_conv, z = xz.chunk(2, dim=-1)
        
        # 3. 1D 卷积
        # 准备 Conv1d: (B, E, L)
        x_conv = x_conv.permute(0, 2, 1)
        x_conv = self.conv1d(x_conv)
        x_conv = x_conv.permute(0, 2, 1)
        # -> (B, L, E)
        
        x_conv = self.act(x_conv)
        
        # 4. SSM (GRU)
        # ssm_out: (B, L, E)
        ssm_out, _ = self.ssm_replacement(x_conv)
        
        # 5. 门控 (Gating)
        # out: (B, L, E)
        out = ssm_out * self.act(z) # SiLU(z)
        out = self.dropout(out)
        
        # 6. 输出投射
        # out: (B, L, D)
        out = self.out_proj(out)
        
        # 7. 残差连接
        return out + residual

class MambaLikeModel(nn.Module):
    """
    基于 Mamba-like 块的完整模型
    """
    def __init__(self, input_dim=7, d_model=64, num_layers=2, kernel_size=3, dropout=0.1):
        super().__init__()
        
        # 1. 嵌入层
        self.input_proj = nn.Linear(input_dim, d_model)
        
        # 2. Mamba-like 块堆叠
        self.layers = nn.ModuleList(
            [MambaLikeBlock(d_model, kernel_size=kernel_size, dropout=dropout) for _ in range(num_layers)]
        )
        
        # 3. 最终归一化和输出
        self.norm = nn.LayerNorm(d_model)
        self.fc_out = nn.Linear(d_model, 1)

    def forward(self, x_combined):
        # x_combined: (B, L, 7)
        
        # 1. 输入投射
        x = self.input_proj(x_combined) # (B, L, D)
        
        # 2. Mamba-like 核心层
        for layer in self.layers:
            x = layer(x)
        
        # 3. 最终归一化
        x = self.norm(x)
        
        # 4. 使用最后一个时间步的特征进行预测
        last_token_features = x[:, -1, :] # (B, D)
        
        # 5. 输出
        return self.fc_out(last_token_features).squeeze(-1)

# ===================== 3. 辅助函数 (工具 & 训练) =====================

def inverse_transform(values, mean, std):
    return values * std + mean

def plot_predictions(trues, preds, title, ylabel, num_points=200):
    plt.figure(figsize=(12, 6))
    plt.plot(trues[:num_points], label="真实值", marker="o", markersize=3, alpha=0.7)
    plt.plot(preds[:num_points], label="预测值", marker="x", markersize=3, linestyle="--", alpha=0.7)
    plt.title(title, fontsize=16)
    plt.xlabel("样本序号", fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.legend()
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(f"{title.replace(' ', '_').lower()}.png")
    print(f"预测图已保存为: {title.replace(' ', '_').lower()}.png")

def run_training(model, train_loader, val_loader, device, epochs=100, lr=2e-4, early_stop_patience=10):
    """
    标准的单模型训练循环
    """
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=lr)
    
    best_val_loss = float('inf')
    wait = 0
    
    # 【修改】 更新打印信息
    print(f"开始训练 {model.__class__.__name__} (预测设定温度)...")
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for batch_idx, (X, y_future, y_set) in enumerate(train_loader):
            X, y_future, y_set = X.to(device), y_future.to(device), y_set.to(device)
            seq_len = X.shape[1]

            # --- 准备模型输入 (7个特征) ---
            # 【修改】 【目标: 预测设定温度】 输入是 X + 未来温度
            y_future_expanded = y_future.unsqueeze(-1).expand(-1, seq_len).unsqueeze(-1)
            model_input = torch.cat([X, y_future_expanded], dim=2)

            # --- 前向传播 ---
            y_pred = model(model_input)
            
            # 【修改】 【目标: 预测设定温度】 损失函数的目标是 y_set
            loss = criterion(y_pred, y_set)
            
            # --- 反向传播 ---
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            epoch_loss += loss.item()

        # --- 验证 ---
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for Xv, y_fv, y_sv in val_loader:
                Xv, y_fv, y_sv = Xv.to(device), y_fv.to(device), y_sv.to(device)
                seq_len_v = Xv.shape[1]
                
                # 准备输入
                # 【修改】 使用 y_fv (future) 作为第7个特征
                y_fv_expanded = y_fv.unsqueeze(-1).expand(-1, seq_len_v).unsqueeze(-1)
                model_input_v = torch.cat([Xv, y_fv_expanded], dim=2)
                
                y_pred_v = model(model_input_v)
                # 【修改】 验证损失的目标是 y_sv (set)
                val_loss += criterion(y_pred_v, y_sv).item()
        
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {epoch_loss/len(train_loader):.6f} | Val Loss: {avg_val_loss:.6f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            wait = 0
            torch.save(model.state_dict(), f"best_{model.__class__.__name__}.pth")
        else:
            wait += 1
            if wait >= early_stop_patience:
                print(f"验证损失在 {early_stop_patience} 个 epochs 内没有改善，提前停止。")
                break
                
    print(f"训练完成。最佳验证损失: {best_val_loss:.6f}")
    model.load_state_dict(torch.load(f"best_{model.__class__.__name__}.pth"))
    return model


# ===================== 4. 主程序入口 =====================
if __name__ == "__main__":
    
    # --- 1. 基本配置 ---
    # 【修改】 使用您指定的路径
    file_path = r"C:\\Users\\ZAK\\Desktop\\set2.xlsx"
    
    if not os.path.exists(file_path):
        print(f"错误: 找不到文件 '{file_path}'。")
        print("请确保该路径是正确的。")
    else:
        seq_len, batch_size, epochs, lr = 24, 32, 100, 2e-4
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")

        # --- 2. 加载和预处理数据 (与您保持一致) ---
        print(f"正在从 {file_path} 加载数据...")
        df = pd.read_excel(file_path)
        # 使用您代码中的列名
        df.columns = ['ID', 'Hour', '室外温度', '室内温度', '设定温度', '送风温度', '送风速度', '室内实际温度Y']
        df['温差特征'] = (df['室内温度'] - df['设定温度']).clip(lower=0) / 10
        
        feature_cols = ['室外温度', '室内温度', '设定温度', '送风温度', '送风速度', '温差特征', '室内实际温度Y']
        data = df[feature_cols].apply(pd.to_numeric, errors='coerce').values.astype(float)
        
        if np.isnan(data).any():
            print("数据中存在NaN值，正在使用前向填充和后向填充处理...")
            data = pd.DataFrame(data).fillna(method='ffill').fillna(method='bfill').values

        data_mean, data_std = data.mean(axis=0), data.std(axis=0)
        data_std[data_std == 0] = 1
        data_norm = (data - data_mean) / data_std
        print("数据加载和归一化完成。")

        # --- 3. 创建数据集和加载器 ---
        dataset = TempDataset(data_norm, seq_len=seq_len)
        train_size, val_size = int(0.7 * len(dataset)), int(0.15 * len(dataset))
        test_size = len(dataset) - train_size - val_size
        
        torch.manual_seed(42)
        train_set, val_set, test_set = torch.utils.data.random_split(dataset, [train_size, val_size, test_size])
        
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
        print(f"数据集拆分: 训练集 {train_size}, 验证集 {val_size}, 测试集 {test_size}")

        # --- 4. 实例化 Mamba-like 模型 ---
        model_mamba_like = MambaLikeModel(
            input_dim=7, 
            d_model=64, 
            num_layers=2, 
            kernel_size=3,
            dropout=0.1
        ).to(device)

        # --- 5. 训练模型 ---
        model_mamba_like = run_training(model_mamba_like, train_loader, val_loader, device, epochs=epochs, lr=lr)

        # --- 6. 在测试集上评估 ---
        print("\n在测试集上评估最佳模型...")
        model_mamba_like.eval()
        # 【修改】 重命名列表
        preds_set, trues_set = [], []
        
        with torch.no_grad():
            for X, y_f, y_s in test_loader:
                X, y_f, y_s = X.to(device), y_f.to(device), y_s.to(device)
                seq_len_test = X.shape[1]
                
                # 【修改】 准备输入 (X + 未来温度)
                y_f_expanded = y_f.unsqueeze(-1).expand(-1, seq_len_test).unsqueeze(-1)
                model_input_test = torch.cat([X, y_f_expanded], dim=2)
                
                # 【修改】 预测设定温度
                y_set_pred = model_mamba_like(model_input_test)
                
                preds_set.extend(y_set_pred.cpu().numpy())
                trues_set.extend(y_s.cpu().numpy())

        # --- 7. 反归一化并报告结果 ---
        # 【修改】 索引2对应 '设定温度'
        preds_set_real = inverse_transform(np.array(preds_set), data_mean[2], data_std[2])
        trues_set_real = inverse_transform(np.array(trues_set), data_mean[2], data_std[2])
        
        # 【修改】 计算 MAE 和 MSE
        mae_set = mean_absolute_error(trues_set_real, preds_set_real)
        mse_set = mean_squared_error(trues_set_real, preds_set_real)
        
        print(f"\n=========================================")
        # 【修改】 更新打印信息
        print(f"Mamba-like 模型 - 测试集评估 (当前设定温度):")
        print(f"  MAE: {mae_set:.4f}")
        print(f"  MSE: {mse_set:.4f}")
        print(f"=========================================")

        # --- 8. 绘制结果图 ---
        plt.rcParams['font.sans-serif'] = ['SimHei'] 
        plt.rcParams['axes.unicode_minus'] = False
        
        # 【修改】 更新绘图函数
        plot_predictions(trues_set_real, preds_set_real, title="Mamba-like 模型 当前设定温度预测", ylabel="温度 (°C)")