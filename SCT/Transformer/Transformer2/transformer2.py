import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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

# ===================== 2. Transformer 基线模型定义 =====================

class PositionalEncoding(nn.Module):
    """
    标准的 Transformer 位置编码
    """
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (seq_len, batch_size, d_model)
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class TransformerModel(nn.Module):
    """
    标准的 Transformer Encoder 模型
    """
    def __init__(self, input_dim=7, d_model=64, nhead=4, num_layers=2, dropout=0.1, seq_len=24):
        super(TransformerModel, self).__init__()
        
        # 1. 输入投射层 (将 7 维特征 投射到 d_model 维)
        self.input_proj = nn.Linear(input_dim, d_model)
        
        # 2. 位置编码
        # 注意：PyTorch 的 Transformer 默认期望 (seq_len, batch, dim)
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len=seq_len + 1)
        
        # 3. Transformer Encoder
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dropout=dropout, 
            batch_first=False # 我们将遵循 (seq_len, batch, dim)
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        
        # 4. 输出层
        self.fc_out = nn.Linear(d_model, 1)
        self.d_model = d_model

    def forward(self, x_combined):
        # x_combined shape: (batch_size, seq_len, 7)
        
        # 1. 输入投射
        # x_proj shape: (batch_size, seq_len, d_model)
        x_proj = self.input_proj(x_combined)
        
        # 2. 转换维度以匹配 Transformer 期望
        # x_perm shape: (seq_len, batch_size, d_model)
        # 乘以 sqrt(d_model) 是 Transformer 的标准做法
        x_perm = x_proj.permute(1, 0, 2) * math.sqrt(self.d_model)
        
        # 3. 添加位置编码
        x_pos = self.pos_encoder(x_perm)
        
        # 4. 传入 Transformer Encoder
        # output shape: (seq_len, batch_size, d_model)
        output = self.transformer_encoder(x_pos)
        
        # 5. 提取最后一个时间步的输出
        # last_output shape: (batch_size, d_model)
        last_output = output[-1, :, :] 
        
        # 6. 通过全连接层
        # final_out shape: (batch_size, 1)
        final_out = self.fc_out(last_output)
        
        return final_out.squeeze(-1)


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

        # --- 4. 实例化 Transformer 模型 ---
        model_tf = TransformerModel(
            input_dim=7, 
            d_model=64, 
            nhead=4, 
            num_layers=2,
            dropout=0.1,
            seq_len=seq_len
        ).to(device)

        # --- 5. 训练模型 ---
        model_tf = run_training(model_tf, train_loader, val_loader, device, epochs=epochs, lr=lr)

        # --- 6. 在测试集上评估 ---
        print("\n在测试集上评估最佳模型...")
        model_tf.eval()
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
                y_set_pred = model_tf(model_input_test)
                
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
        print(f"Transformer 模型 - 测试集评估 (当前设定温度):")
        print(f"  MAE: {mae_set:.4f}")
        print(f"  MSE: {mse_set:.4f}")
        print(f"=========================================")

        # --- 8. 绘制结果图 ---
        plt.rcParams['font.sans-serif'] = ['SimHei'] 
        plt.rcParams['axes.unicode_minus'] = False
        
        # 【修改】 更新绘图函数
        plot_predictions(trues_set_real, preds_set_real, title="Transformer 模型 当前设定温度预测", ylabel="温度 (°C)")