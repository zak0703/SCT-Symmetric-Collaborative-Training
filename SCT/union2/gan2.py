import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from sklearn.metrics import mean_squared_error
import math
import matplotlib.pyplot as plt

# 开启PyTorch的异常检测功能
torch.autograd.set_detect_anomaly(True)

# ===================== 数据集类 (已修改) =====================
# 目标：为每个样本提供 X(历史), y_set(当前设定温度), y_future(未来室内温度)
class TempDataset(Dataset):
    def __init__(self, data, seq_len=24):
        self.seq_len = seq_len
        self.X, self.y_future, self.y_set = self.create_sequences(data)

    def create_sequences(self, data):
        X, y_future, y_set = [], [], []
        # 预测未来4小时后的温度
        for i in range(len(data) - self.seq_len - 4):
            # 输入特征为 X1, X2, X3, X4, X5, X6 (索引0-5)
            seq_x = data[i:i + self.seq_len, 0:6] 
            # 目标Y为4小时后室内温度，在原数据中是第7列 (索引6)
            target_future = data[i + self.seq_len + 4 - 1, 6] 
            # 目标X3为当前设定温度，在原数据中是第3列 (索引2)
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

# ===================== 模型定义 (已恢复并重命名) =====================

# 模块一: DA-RAU-F 模型，用于预测“设定温度”
class SetPointPredictor(nn.Module):
    # (此为DA_RAU_F_Model的原始代码)
    def __init__(self, input_dim, hidden_dim=64, num_heads=4, dropout=0.1):
        super(SetPointPredictor, self).__init__()
        self.hidden_dim = hidden_dim
        self.feature_attention_net = nn.Sequential(
            nn.Linear(input_dim, input_dim), nn.Tanh(), nn.Linear(input_dim, input_dim)
        )
        self.multihead_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.W_z = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.W_r = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.W_h = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.W_f = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.fc = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        attention_scores = self.feature_attention_net(x)
        attention_weights = torch.softmax(attention_scores, dim=-1)
        x_weighted = x * attention_weights
        h_t = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        hidden_states = []
        for t in range(seq_len):
            x_t = x_weighted[:, t, :]
            combined = torch.cat((x_t, h_t), dim=1)
            z_t = torch.sigmoid(self.W_z(combined))
            r_t = torch.sigmoid(self.W_r(combined))
            f_t = torch.sigmoid(self.W_f(combined))
            h_tilde = torch.tanh(self.W_h(torch.cat((x_t, r_t * h_t), dim=1)))
            if len(hidden_states) > 0:
                keys_values = torch.stack(hidden_states, dim=1)
                attn_output, _ = self.multihead_attn(h_t.unsqueeze(1), keys_values, keys_values)
                h_hat = attn_output.squeeze(1)
            else:
                h_hat = h_tilde
            h_t = (1 - z_t) * h_t + z_t * ((1 - f_t) * h_tilde + f_t * h_hat)
            hidden_states.append(h_t)
        out = self.dropout(h_t)
        out = self.bn(out)
        return self.fc(out).squeeze(-1)

# 模块二: Transformer 模型，用于预测“未来室内温度”
# 它的输入是 原始6个特征 + 1个设定温度特征 = 7个特征
class FutureTempPredictor(nn.Module):
    # (此为TransformerModel的原始代码)
    def __init__(self, input_dim=7, hidden_dim=64, num_heads=4, num_layers=2, dropout=0.1):
        super(FutureTempPredictor, self).__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x shape: (batch_size, seq_len, 7)
        x = self.input_proj(x)
        x = self.transformer(x)
        x = x[:, -1, :] # 取序列最后一个时间步的输出
        x = self.dropout(x)
        return self.fc(x).squeeze()

# ===================== [核心修改] 协同训练函数 =====================
def train_cooperative(train_loader, val_loader,
                      set_predictor, future_predictor,
                      opt_S, opt_F,
                      mse_loss,
                      device, epochs=50,
                      consistency_weight=0.5, early_stop_patience=10):
    best_val_loss = float('inf')
    wait = 0

    for epoch in range(epochs):
        set_predictor.train()
        future_predictor.train()
        total_loss_s, total_loss_f = 0.0, 0.0

        for batch_idx, (X, y_future_real, y_set_real) in enumerate(train_loader):
            X, y_future_real, y_set_real = X.to(device), y_future_real.to(device), y_set_real.to(device)
            seq_len = X.shape[1]

            opt_S.zero_grad()
            opt_F.zero_grad()

            # --- 1. SetPointPredictor的预测与损失 ---
            # 它只根据历史X进行预测，所以只有一次前向传播
            y_set_pred = set_predictor(X)
            loss_S = mse_loss(y_set_pred, y_set_real)
            total_loss_s += loss_S.item()
            
            # --- 2. FutureTempPredictor的两次预测 ---
            #   a) 使用“真实设定温度”进行预测
            #      将y_set_real扩展为(batch, seq_len, 1)的形状以拼接
            y_set_real_expanded = y_set_real.unsqueeze(1).repeat(1, seq_len).unsqueeze(2)
            X_with_real_set = torch.cat([X, y_set_real_expanded], dim=2)
            y_future_pred_from_real = future_predictor(X_with_real_set)

            #   b) 使用“预测的设定温度”进行预测
            #      将y_set_pred扩展为(batch, seq_len, 1)的形状以拼接
            #      使用.detach()来防止此处的梯度回传到SetPointPredictor，因为S的损失已经独立计算
            y_set_pred_expanded = y_set_pred.detach().unsqueeze(1).repeat(1, seq_len).unsqueeze(2)
            X_with_pred_set = torch.cat([X, y_set_pred_expanded], dim=2)
            y_future_pred_from_pred = future_predictor(X_with_pred_set)

            # --- 3. FutureTempPredictor的总损失 ---
            #   a) 真实路径的准确性损失
            loss_F_real_path = mse_loss(y_future_pred_from_real, y_future_real)
            #   b) 预测路径的准确性损失
            loss_F_pred_path = mse_loss(y_future_pred_from_pred, y_future_real)
            #   c) 一致性损失：鼓励模型在输入真实值和预测值时，能得到相似的结果
            loss_F_consistency = mse_loss(y_future_pred_from_real, y_future_pred_from_pred)
            
            # 总损失
            loss_F = loss_F_real_path + loss_F_pred_path + consistency_weight * loss_F_consistency
            total_loss_f += loss_F.item()

            # --- 4. 反向传播与优化 ---
            # 两个模型的损失是独立的，可以分别反向传播
            loss_S.backward()
            loss_F.backward()
            
            opt_S.step()
            opt_F.step()

        avg_loss_s = total_loss_s / len(train_loader)
        avg_loss_f = total_loss_f / len(train_loader)

        # --- 验证 ---
        set_predictor.eval()
        future_predictor.eval()
        val_loss = 0.0
        with torch.no_grad():
            for Xv, y_fv, y_sv in val_loader:
                Xv, y_fv, y_sv = Xv.to(device), y_fv.to(device), y_sv.to(device)
                y_set_pred_v = set_predictor(Xv)
                y_set_pred_v_expanded = y_set_pred_v.unsqueeze(1).repeat(1, Xv.shape[1]).unsqueeze(2)
                Xv_with_set = torch.cat([Xv, y_set_pred_v_expanded], dim=2)
                y_future_pred_v = future_predictor(Xv_with_set)
                
                # 验证损失是两个模型在实际推理路径上的MSE之和
                val_loss += mse_loss(y_set_pred_v, y_sv).item() + mse_loss(y_future_pred_v, y_fv).item()
        
        avg_val_loss = val_loss / len(val_loader)
        print(f"Epoch {epoch+1}/{epochs} | SetPoint Loss={avg_loss_s:.6f} | FutureTemp Loss={avg_loss_f:.6f} | Val Loss={avg_val_loss:.6f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            wait = 0
            torch.save(set_predictor.state_dict(), "best_set_predictor.pth")
            torch.save(future_predictor.state_dict(), "best_future_predictor.pth")
        else:
            wait += 1
            if wait >= early_stop_patience:
                print("Early stopping.")
                break

# ===================== 工具函数 (无修改) =====================
def inverse_transform(values, mean, std):
    return values * std + mean

def plot_predictions(trues, preds, title, ylabel, num_points=200):
    plt.figure(figsize=(10, 5))
    plt.plot(trues[:num_points], label="真实值", marker="o", markersize=3)
    plt.plot(preds[:num_points], label="预测值", marker="x", markersize=3, linestyle="--")
    plt.title(title)
    plt.xlabel("样本序号")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.show()

# ===================== 主程序 =====================
if __name__ == "__main__":
    # --- 数据预处理 ---
    file_path = r"C:\\Users\\ZAK\\Desktop\\set2.xlsx"
    df = pd.read_excel(file_path)
    df.columns = ['ID', 'Hour', 'X1', 'X2', 'X3', 'X4', 'X5', 'Y']
    df['X6'] = (df['X1'] - df['X2']).clip(lower=0) / 10
    
    feature_cols = ['X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'Y'] 
    data = df[feature_cols].apply(pd.to_numeric, errors='coerce').values.astype(float)
    if np.isnan(data).any():
        data = pd.DataFrame(data).fillna(method='ffill').fillna(method='bfill').values

    # --- 参数设置 ---
    seq_len, batch_size, epochs, lr = 24, 32, 100, 2e-4
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # --- 数据归一化和加载 ---
    data_mean, data_std = data.mean(axis=0), data.std(axis=0)
    data_std[data_std == 0] = 1
    data_norm = (data - data_mean) / data_std

    dataset = TempDataset(data_norm, seq_len=seq_len)
    train_size = int(0.7 * len(dataset))
    val_size = int(0.15 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    train_set, val_set, test_set = torch.utils.data.random_split(dataset, [train_size, val_size, test_size])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    # --- 模型初始化 ---
    set_predictor = SetPointPredictor(input_dim=6).to(device)
    future_predictor = FutureTempPredictor(input_dim=7).to(device)

    opt_S = Adam(set_predictor.parameters(), lr=lr)
    opt_F = Adam(future_predictor.parameters(), lr=lr)
    mse_loss = nn.MSELoss()

    # --- 训练 ---
    train_cooperative(train_loader, val_loader,
                      set_predictor, future_predictor,
                      opt_S, opt_F, mse_loss, device, epochs=epochs)

    # --- 测试与评估 ---
    set_predictor.load_state_dict(torch.load("best_set_predictor.pth"))
    future_predictor.load_state_dict(torch.load("best_future_predictor.pth"))
    set_predictor.eval()
    future_predictor.eval()
    
    preds_future, trues_future = [], []
    preds_set, trues_set = [], []

    with torch.no_grad():
        for X, y_f, y_s in test_loader:
            X, y_f, y_s = X.to(device), y_f.to(device), y_s.to(device)
            y_set_pred = set_predictor(X)
            
            y_set_pred_expanded = y_set_pred.unsqueeze(1).repeat(1, X.shape[1]).unsqueeze(2)
            X_with_set = torch.cat([X, y_set_pred_expanded], dim=2)
            y_future_pred = future_predictor(X_with_set)
            
            preds_future.extend(y_future_pred.cpu().numpy())
            trues_future.extend(y_f.cpu().numpy())
            preds_set.extend(y_set_pred.cpu().numpy())
            trues_set.extend(y_s.cpu().numpy())

    # --- 反归一化和结果输出 ---
    preds_future_real = inverse_transform(np.array(preds_future), data_mean[6], data_std[6])
    trues_future_real = inverse_transform(np.array(trues_future), data_mean[6], data_std[6])
    preds_set_real = inverse_transform(np.array(preds_set), data_mean[2], data_std[2])
    trues_set_real = inverse_transform(np.array(trues_set), data_mean[2], data_std[2])

    rmse_future = math.sqrt(mean_squared_error(trues_future_real, preds_future_real))
    rmse_set = math.sqrt(mean_squared_error(trues_set_real, preds_set_real))
    print(f"\nTest RMSE (未来室内温度): {rmse_future:.4f}")
    print(f"Test RMSE (当前设定温度): {rmse_set:.4f}")

    # --- 可视化 ---
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    plot_predictions(trues_future_real, preds_future_real, title="未来室内温度预测", ylabel="温度 (°C)")
    plot_predictions(trues_set_real, preds_set_real, title="当前设定温度预测", ylabel="温度 (°C)")

