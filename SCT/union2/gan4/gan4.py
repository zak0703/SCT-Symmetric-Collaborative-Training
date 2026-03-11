#informer+变体GRU
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F  # [新增] Informer Encoder Layer 需要用到
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from sklearn.metrics import mean_squared_error
import math
import matplotlib.pyplot as plt

# 开启PyTorch的异常检测功能
torch.autograd.set_detect_anomaly(True)

# ===================== 数据集类 (无修改) =====================
class TempDataset(Dataset):
    def __init__(self, data, seq_len=24):
        self.seq_len = seq_len
        self.X, self.y_future, self.y_set = self.create_sequences(data)

    def create_sequences(self, data):
        X, y_future, y_set = [], [], []
        for i in range(len(data) - self.seq_len - 4):
            seq_x = data[i:i + self.seq_len, 0:6]
            target_future = data[i + self.seq_len + 4 - 1, 6]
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

# ===================== 模型定义 =====================

# 模块一: DA-RAU-F 模型 (无修改)
class SetPointPredictor(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=64, num_heads=4, dropout=0.1):
        super(SetPointPredictor, self).__init__()
        self.hidden_dim = hidden_dim
        self.feature_attention_net = nn.Sequential(
            nn.Linear(input_dim, input_dim), nn.Tanh(), nn.Linear(input_dim, input_dim)
        )
        # 注意：这里仍然是标准的多头注意力，不是ProbSparse
        self.multihead_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.W_z = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.W_r = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.W_h = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.W_f = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.fc = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_with_future_temp):
        batch_size, seq_len, _ = x_with_future_temp.shape
        attention_scores = self.feature_attention_net(x_with_future_temp)
        attention_weights = torch.softmax(attention_scores, dim=-1)
        x_weighted = x_with_future_temp * attention_weights
        h_t = torch.zeros(batch_size, self.hidden_dim, device=x_with_future_temp.device)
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

# --- [新增] Informer 核心组件 ---

class ProbSparseAttention(nn.Module):
    """
    Informer 中定义的概率稀疏自注意力机制
    """
    def __init__(self, d_model, n_heads, factor=5, dropout=0.1):
        super(ProbSparseAttention, self).__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_keys = d_model // n_heads
        self.d_values = d_model // n_heads
        self.factor = factor  # Informer中的 'c' 超参数
        
        self.query_projection = nn.Linear(d_model, self.d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, self.d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, self.d_values * n_heads)
        self.out_projection = nn.Linear(self.d_values * n_heads, d_model)
        self.dropout = nn.Dropout(dropout)

    def _prob_sparse(self, Q, K, B, L_Q, L_K, H, E):
        """
        计算稀疏矩阵
        Q: (B, H, L_Q, E)
        K: (B, H, L_K, E)
        """
        # 1. 确定采样数量 u
        # u = c * ln(L_K)
        u = self.factor * math.ceil(math.log(L_K))
        u = int(u)
        if u > L_K: u = L_K

        # 2. 计算采样分数 (B, H, L_Q, L_K)
        scores_sample = torch.matmul(Q, K.transpose(-2, -1))
        
        # 3. 找到 top-u 个键 (keys)
        # 论文中使用了更复杂的 KL 散度近似，这里我们使用一个简化的实现：
        # 对每个查询，直接从分数中选择 top-u 个键
        top_k_scores, top_k_indices = torch.topk(scores_sample, k=u, dim=-1)

        # 4. 创建稀疏掩码
        mask = torch.full_like(scores_sample, -float('inf'))
        mask.scatter_(-1, top_k_indices, 0)
        
        return mask

    def forward(self, queries, keys, values):
        # queries, keys, values: (B, L, D_model)
        B, L_Q, _ = queries.shape
        _, L_K, _ = keys.shape
        _, L_V, _ = values.shape
        
        # 1. 投影 Q, K, V
        # (B, L, D_model) -> (B, L, H, E) -> (B, H, L, E)
        Q = self.query_projection(queries).view(B, L_Q, self.n_heads, self.d_keys).transpose(1, 2)
        K = self.key_projection(keys).view(B, L_K, self.n_heads, self.d_keys).transpose(1, 2)
        V = self.value_projection(values).view(B, L_V, self.n_heads, self.d_values).transpose(1, 2)
        
        # 2. 获取 ProbSparse 掩码
        # (B, H, L_Q, E) @ (B, H, E, L_K)
        attn_mask = self._prob_sparse(Q, K, B, L_Q, L_K, self.n_heads, self.d_keys)
        
        # 3. 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_keys)
        
        # 4. 应用掩码
        scores.masked_fill_(attn_mask == -float('inf'), -float('inf'))
        
        # 5. Softmax
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # 6. 计算上下文向量
        context = torch.matmul(attn_weights, V) # (B, H, L_Q, E_v)
        
        # 7. 拼接多头并输出
        context = context.transpose(1, 2).contiguous().view(B, L_Q, -1) # (B, L_Q, H * E_v)
        
        return self.out_projection(context)

class InformerEncoderLayer(nn.Module):
    """
    Informer 编码器层
    包含: ProbSparseAttention, 1D卷积构成的FFN, 残差连接, LayerNorm
    """
    def __init__(self, d_model, n_heads, d_ff=None, factor=5, dropout=0.1, activation='relu'):
        super(InformerEncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = ProbSparseAttention(d_model, n_heads, factor, dropout)
        
        # Informer 使用 Conv1d 代替 Linear 来实现 FFN
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == 'relu' else F.gelu

    def forward(self, x):
        # x shape: (B, L, D_model)
        
        # 1. Attention + 残差 + Norm
        attn_out = self.attention(x, x, x)
        x = x + self.dropout(attn_out)
        x = self.norm1(x)
        
        # 2. FFN (Conv1d) + 残差 + Norm
        y = x
        # (B, L, D_model) -> (B, D_model, L) 
        y = y.transpose(-1, 1)
        # (B, D_model, L) -> (B, D_ff, L) -> (B, D_model, L)
        y = self.conv2(self.activation(self.conv1(y)))
        # (B, D_model, L) -> (B, L, D_model)
        y = y.transpose(-1, 1)
        
        x = x + self.dropout(y)
        x = self.norm2(x)
        
        return x

class InformerEncoder(nn.Module):
    """
    Informer 编码器
    堆叠多个 InformerEncoderLayer
    """
    def __init__(self, num_layers, d_model, n_heads, d_ff=None, factor=5, dropout=0.1):
        super(InformerEncoder, self).__init__()
        self.layers = nn.ModuleList([
            InformerEncoderLayer(d_model, n_heads, d_ff, factor, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x shape: (B, L, D_model)
        for layer in self.layers:
            x = layer(x)
        
        x = self.norm(x)
        return x

# --- [核心修改] 模块二: FutureTempPredictor (使用Informer) ---

class FutureTempPredictor(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=64, num_heads=4, num_layers=2, factor=5, dropout=0.1):
        """
        参数:
        input_dim (int): 输入特征维度 (7)
        hidden_dim (int): 模型的隐藏维度 (d_model) (64)
        num_heads (int): 注意力头数 (4)
        num_layers (int): InformerEncoderLayer 的层数 (2)
        factor (int): ProbSparseAttention 的采样因子 'c' (5)
        dropout (float): Dropout 比例 (0.1)
        """
        super(FutureTempPredictor, self).__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # [修改] 使用我们定义的 InformerEncoder
        self.transformer = InformerEncoder(
            num_layers=num_layers,
            d_model=hidden_dim,
            n_heads=num_heads,
            d_ff=hidden_dim * 4,  # FFN的中间维度，通常是 d_model 的4倍
            factor=factor,
            dropout=dropout
        )
        
        self.fc = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim) # 在最后FC前加一个Norm

    def forward(self, x_with_set_temp):
        # x_with_set_temp shape: (batch_size, seq_len, 7)
        
        # 1. 输入投影
        x = self.input_proj(x_with_set_temp) # (B, L, 7) -> (B, L, hidden_dim)
        
        # 2. 通过 Informer 编码器
        x = self.transformer(x) # (B, L, hidden_dim)
        
        # 3. 取序列的最后一个时间步的输出
        x = x[:, -1, :] # (B, hidden_dim)
        x = self.norm(x) # 归一化
        
        # 4. 最终全连接层
        x = self.dropout(x)
        return self.fc(x).squeeze()

# ===================== 协同训练函数 (无修改) =====================
def train_cooperative_symmetric(train_loader, val_loader,
                                set_predictor, future_predictor,
                                opt_S, opt_F, mse_loss, device, epochs=50,
                                consistency_weight_S=0.5, consistency_weight_F=0.5, 
                                early_stop_patience=10):
    best_val_loss = float('inf')
    wait = 0

    for epoch in range(epochs):
        set_predictor.train()
        future_predictor.train()

        for batch_idx, (X, y_future_real, y_set_real) in enumerate(train_loader):
            X, y_future_real, y_set_real = X.to(device), y_future_real.to(device), y_set_real.to(device)
            seq_len = X.shape[1]

            # --- 准备输入 ---
            y_set_real_expanded = y_set_real.unsqueeze(1).repeat(1, seq_len).unsqueeze(2)
            X_with_real_set = torch.cat([X, y_set_real_expanded], dim=2)
            
            y_future_real_expanded = y_future_real.unsqueeze(1).repeat(1, seq_len).unsqueeze(2)
            X_with_real_future = torch.cat([X, y_future_real_expanded], dim=2)

            # --- 1. 执行所有前向传播 ---
            # a) FutureTempPredictor 的两次预测 (用于反馈给 SetPointPredictor)
            y_set_pred_for_F = set_predictor(X_with_real_future)
            y_set_pred_expanded = y_set_pred_for_F.unsqueeze(1).repeat(1, seq_len).unsqueeze(2)
            X_with_pred_set = torch.cat([X, y_set_pred_expanded], dim=2)
            
            y_future_pred_from_real_set = future_predictor(X_with_real_set)
            y_future_pred_from_pred_set = future_predictor(X_with_pred_set)

            # b) SetPointPredictor 的两次预测 (用于反馈给 FutureTempPredictor)
            y_future_pred_for_S = future_predictor(X_with_real_set)
            y_future_pred_expanded = y_future_pred_for_S.unsqueeze(1).repeat(1, seq_len).unsqueeze(2)
            X_with_pred_future = torch.cat([X, y_future_pred_expanded], dim=2)

            y_set_pred_from_real_future = set_predictor(X_with_real_future)
            y_set_pred_from_pred_future = set_predictor(X_with_pred_future)
            
            # --- 2. 计算总损失 ---
            # a) 基础准确性损失
            loss_S_accuracy = mse_loss(y_set_pred_from_real_future, y_set_real)
            loss_F_accuracy = mse_loss(y_future_pred_from_real_set, y_future_real)
            
            # b) 一致性损失 (双向反馈)
            loss_consistency_for_S = mse_loss(y_future_pred_from_real_set, y_future_pred_from_pred_set)
            loss_consistency_for_F = mse_loss(y_set_pred_from_real_future, y_set_pred_from_pred_future)

            total_loss = (loss_S_accuracy + loss_F_accuracy + 
                          consistency_weight_S * loss_consistency_for_S + 
                          consistency_weight_F * loss_consistency_for_F)

            # --- 3. 反向传播与优化 ---
            opt_S.zero_grad()
            opt_F.zero_grad()
            total_loss.backward()
            opt_S.step()
            opt_F.step()

        # --- 验证 ---
        set_predictor.eval()
        future_predictor.eval()
        val_loss = 0.0
        with torch.no_grad():
            for Xv, y_fv, y_sv in val_loader:
                Xv, y_fv, y_sv = Xv.to(device), y_fv.to(device), y_sv.to(device)
                
                # 模拟测试时的两步预测流程
                y_set_init_guess_v = Xv[:, -1, 2].unsqueeze(1).repeat(1, Xv.shape[1]).unsqueeze(2)
                Xv_with_set_guess = torch.cat([Xv, y_set_init_guess_v], dim=2)
                y_future_pred_v = future_predictor(Xv_with_set_guess)
                
                y_future_pred_v_expanded = y_future_pred_v.unsqueeze(1).repeat(1, Xv.shape[1]).unsqueeze(2)
                Xv_with_future = torch.cat([Xv, y_future_pred_v_expanded], dim=2)
                y_set_pred_v = set_predictor(Xv_with_future)
                
                val_loss += mse_loss(y_set_pred_v, y_sv).item() + mse_loss(y_future_pred_v, y_fv).item()
        
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        print(f"Epoch {epoch+1}/{epochs} | Val Loss={avg_val_loss:.6f}")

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

# ===================== 主程序 (无修改) =====================
if __name__ == "__main__":
    file_path = r"C:\\Users\\ZAK\\Desktop\\set2.xlsx"
    df = pd.read_excel(file_path)
    df.columns = ['ID', 'Hour', 'X1', 'X2', 'X3', 'X4', 'X5', 'Y']
    df['X6'] = (df['X1'] - df['X2']).clip(lower=0) / 10
    
    feature_cols = ['X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'Y'] 
    data = df[feature_cols].apply(pd.to_numeric, errors='coerce').values.astype(float)
    if np.isnan(data).any():
        data = pd.DataFrame(data).fillna(method='ffill').fillna(method='bfill').values

    seq_len, batch_size, epochs, lr = 24, 32, 100, 2e-4
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    data_mean, data_std = data.mean(axis=0), data.std(axis=0)
    data_std[data_std == 0] = 1
    data_norm = (data - data_mean) / data_std

    dataset = TempDataset(data_norm, seq_len=seq_len)
    train_size, val_size = int(0.7 * len(dataset)), int(0.15 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    train_set, val_set, test_set = torch.utils.data.random_split(dataset, [train_size, val_size, test_size])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    # 这里的 input_dim=7 和 SetPointPredictor 一致
    set_predictor = SetPointPredictor(input_dim=7).to(device)
    
    # [核心修改] 实例化新的 FutureTempPredictor (使用Informer)
    # 它会使用 __init__ 中定义的默认值 (hidden_dim=64, num_heads=4, num_layers=2 等)
    # 这与您之前的 TransformerEncoder 版本保持一致
    future_predictor = FutureTempPredictor(input_dim=7).to(device)

    opt_S = Adam(set_predictor.parameters(), lr=lr)
    opt_F = Adam(future_predictor.parameters(), lr=lr)
    mse_loss = nn.MSELoss()

    train_cooperative_symmetric(train_loader, val_loader,
                                set_predictor, future_predictor,
                                opt_S, opt_F, mse_loss, device, epochs=epochs)

    set_predictor.load_state_dict(torch.load("best_set_predictor.pth"))
    future_predictor.load_state_dict(torch.load("best_future_predictor.pth"))
    set_predictor.eval()
    future_predictor.eval()
    
    preds_future, trues_future, preds_set, trues_set = [], [], [], []

    with torch.no_grad():
        for X, y_f, y_s in test_loader:
            X, y_f, y_s = X.to(device), y_f.to(device), y_s.to(device)
            
            # 测试流程与之前完全相同
            y_set_init_guess = X[:, -1, 2].unsqueeze(1).repeat(1, X.shape[1]).unsqueeze(2)
            X_with_set_guess = torch.cat([X, y_set_init_guess], dim=2)
            y_future_pred = future_predictor(X_with_set_guess)
            
            y_future_pred_expanded = y_future_pred.unsqueeze(1).repeat(1, X.shape[1]).unsqueeze(2)
            X_with_future = torch.cat([X, y_future_pred_expanded], dim=2)
            y_set_pred = set_predictor(X_with_future)

            preds_future.extend(y_future_pred.cpu().numpy())
            trues_future.extend(y_f.cpu().numpy())
            preds_set.extend(y_set_pred.cpu().numpy())
            trues_set.extend(y_s.cpu().numpy())

    preds_future_real = inverse_transform(np.array(preds_future), data_mean[6], data_std[6])
    trues_future_real = inverse_transform(np.array(trues_future), data_mean[6], data_std[6])
    preds_set_real = inverse_transform(np.array(preds_set), data_mean[2], data_std[2])
    trues_set_real = inverse_transform(np.array(trues_set), data_mean[2], data_std[2])

    rmse_future = math.sqrt(mean_squared_error(trues_future_real, preds_future_real))
    rmse_set = math.sqrt(mean_squared_error(trues_set_real, preds_set_real))
    print(f"\nTest RMSE (未来室内温度): {rmse_future:.4f}")
    print(f"Test RMSE (当前设定温度): {rmse_set:.4f}")

    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    plot_predictions(trues_future_real, preds_future_real, title="未来室内温度预测", ylabel="温度 (°C)")
    plot_predictions(trues_set_real, preds_set_real, title="当前设定温度预测", ylabel="温度 (°C)")