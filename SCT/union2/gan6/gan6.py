import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils import weight_norm
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
# 【修改】 导入 mean_absolute_error
from sklearn.metrics import mean_squared_error, mean_absolute_error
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

# ===================== 模型定义 =====================

# 模块一: DA-RAU-F 模型，用于预测“设定温度” (无修改)
class SetPointPredictor(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=64, num_heads=4, dropout=0.1):
        super(SetPointPredictor, self).__init__()
        self.hidden_dim = hidden_dim
        # 特征注意力
        self.feature_attention_net = nn.Sequential(
            nn.Linear(input_dim, input_dim), nn.Tanh(), nn.Linear(input_dim, input_dim)
        )
        # 多头注意力 (用于时间步)
        self.multihead_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        # GRU变体门控
        self.W_z = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.W_r = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.W_h = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.W_f = nn.Linear(input_dim + hidden_dim, hidden_dim) # 新增的遗忘门
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.fc = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_with_future_temp):
        # x_with_future_temp shape: (batch_size, seq_len, 7)
        batch_size, seq_len, _ = x_with_future_temp.shape
        # 特征注意力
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
            
            # 时间注意力
            if len(hidden_states) > 0:
                keys_values = torch.stack(hidden_states, dim=1)
                attn_output, _ = self.multihead_attn(h_t.unsqueeze(1), keys_values, keys_values)
                h_hat = attn_output.squeeze(1)
            else:
                h_hat = h_tilde # 第一个时间步没有历史，直接使用候选状态
            
            # 结合GRU变体和时间注意力
            h_t = (1 - z_t) * h_t + z_t * ((1 - f_t) * h_tilde + f_t * h_hat)
            hidden_states.append(h_t)
            
        out = self.dropout(h_t)
        out = self.bn(out)
        return self.fc(out).squeeze(-1)

# ===================== 【创新方案】TCCA-Former 模型定义 =====================

# 【错误修复】 TCCA-Former 模块 2.0: 辅助模块 (Chomp1d) 
class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        """
        一个简单的层，用于裁剪掉序列末尾的元素，以实现因果卷积。
        """
        return x[:, :, :-self.chomp_size].contiguous()


# TCCA-Former 模块 2.1: TCN 基本模块 (TemporalBlock)
class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        # 第一个卷积层
        self.conv1 = weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp1 = Chomp1d(padding) # 【错误修复】使用Chomp1d模块替代lambda
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        
        # 第二个卷积层
        self.conv2 = weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp2 = Chomp1d(padding) # 【错误修复】使用Chomp1d模块替代lambda
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        # 整个模块的序列化操作
        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        
        # 如果输入输出通道数不同，需要一个1x1卷积来匹配维度以进行残差连接
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        # x shape: (batch, channels, seq_len)
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

# TCCA-Former 模块 2.2: TCN 主干网络 (TemporalConvNet)
class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size=2, dropout=0.2):
        super(TemporalConvNet, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i # 空洞大小呈指数增长
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size-1) * dilation_size, dropout=dropout)]

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        # x shape: (batch, channels, seq_len)
        return self.network(x)

# TCCA-Former 模块 2.3: 完整的 TCCA-Former 模型
class TCCAFormer(nn.Module):
    """
    时域卷积交叉注意力 Transformer (Temporal Convolutional Cross-Attention Transformer)
    用于替代 FutureTempPredictor
    """
    def __init__(self, input_dim=7, hidden_dim=64, num_heads=4, num_transformer_layers=2,
                 tcn_channels=[64, 64], tcn_kernel_size=3, dropout=0.1):
        super(TCCAFormer, self).__init__()

        # --- 通用输入投射层 ---
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # --- 分支一: 局部纹理提取器 (TCN) ---
        self.tcn = TemporalConvNet(num_inputs=hidden_dim, num_channels=tcn_channels, 
                                   kernel_size=tcn_kernel_size, dropout=dropout)

        # --- 分支二: 全局依赖捕获器 (Transformer) ---
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)

        # --- 创新融合核心: 交叉注意力模块 ---
        self.cross_attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, 
                                                     dropout=dropout, batch_first=True)
        self.fusion_norm = nn.LayerNorm(hidden_dim)
        self.fusion_dropout = nn.Dropout(dropout)
        
        # --- 输出层 ---
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x_with_set_temp):
        # x_with_set_temp shape: (batch_size, seq_len, 7)
        
        # 1. 输入投射
        x_embedded = self.input_proj(x_with_set_temp) # -> (batch, seq_len, hidden_dim)

        # 2. 分支一: 局部特征提取 (TCN)
        # TCN需要 (batch, channels, seq_len) 格式
        tcn_input = x_embedded.permute(0, 2, 1)   # -> (batch, hidden_dim, seq_len)
        tcn_output = self.tcn(tcn_input)          # -> (batch, hidden_dim, seq_len)
        local_features = tcn_output.permute(0, 2, 1) # -> (batch, seq_len, hidden_dim)

        # 3. 分支二: 全局依赖捕获 (Transformer)
        global_features = self.transformer(x_embedded) # -> (batch, seq_len, hidden_dim)
        
        # 4. 交叉注意力融合
        # Query: 来自全局分支 (Transformer)，代表“我需要什么信息”
        # Key/Value: 来自局部分支 (TCN)，代表“我有什么样的局部特征信息”
        fused_features, _ = self.cross_attention(
            query=global_features,
            key=local_features,
            value=local_features
        )
        
        # 添加残差连接和归一化，增强稳定性
        fused_features = self.fusion_norm(global_features + fused_features)
        fused_features = self.fusion_dropout(fused_features)

        # 5. 输出
        # 只使用序列最后一个时间步的融合特征进行预测
        last_timestep_features = fused_features[:, -1, :]
        return self.fc(last_timestep_features).squeeze()


# ===================== 完全对称的协同训练函数 (无修改) =====================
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
            # 真实设定温度，用于训练FutureTempPredictor
            y_set_real_expanded = y_set_real.unsqueeze(-1).expand(-1, seq_len).unsqueeze(-1)
            X_with_real_set = torch.cat([X, y_set_real_expanded], dim=2)
            
            # 真实未来温度，用于训练SetPointPredictor
            y_future_real_expanded = y_future_real.unsqueeze(-1).expand(-1, seq_len).unsqueeze(-1)
            X_with_real_future = torch.cat([X, y_future_real_expanded], dim=2)

            # --- 1. 执行所有前向传播 ---
            # a) FutureTempPredictor 的两次预测
            y_future_pred_from_real_set = future_predictor(X_with_real_set)
            
            # 使用SetPointPredictor的预测结果作为FutureTempPredictor的输入
            y_set_pred_for_F = set_predictor(X_with_real_future).detach() # detach防止梯度影响S
            y_set_pred_expanded = y_set_pred_for_F.unsqueeze(-1).expand(-1, seq_len).unsqueeze(-1)
            X_with_pred_set = torch.cat([X, y_set_pred_expanded], dim=2)
            y_future_pred_from_pred_set = future_predictor(X_with_pred_set)

            # b) SetPointPredictor 的两次预测
            y_set_pred_from_real_future = set_predictor(X_with_real_future)
            
            # 使用FutureTempPredictor的预测结果作为SetPointPredictor的输入
            y_future_pred_for_S = future_predictor(X_with_real_set).detach() # detach防止梯度影响F
            y_future_pred_expanded = y_future_pred_for_S.unsqueeze(-1).expand(-1, seq_len).unsqueeze(-1)
            X_with_pred_future = torch.cat([X, y_future_pred_expanded], dim=2)
            y_set_pred_from_pred_future = set_predictor(X_with_pred_future)
            
            # --- 2. 计算总损失 ---
            # a) 基础准确性损失 (模型对自己真实标签的损失)
            loss_S_accuracy = mse_loss(y_set_pred_from_real_future, y_set_real)
            loss_F_accuracy = mse_loss(y_future_pred_from_real_set, y_future_real)
            
            # b) 一致性损失 (用对方预测值作为输入时的输出，应与用自己真实值作为输入时的输出保持一致)
            loss_consistency_for_S = mse_loss(y_set_pred_from_pred_future, y_set_pred_from_real_future.detach())
            loss_consistency_for_F = mse_loss(y_future_pred_from_pred_set, y_future_pred_from_real_set.detach())

            total_loss = (loss_S_accuracy + loss_F_accuracy + 
                          consistency_weight_S * loss_consistency_for_S + 
                          consistency_weight_F * loss_consistency_for_F)

            # --- 3. 反向传播与优化 ---
            opt_S.zero_grad()
            opt_F.zero_grad()
            total_loss.backward()
            # 梯度裁剪防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(set_predictor.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(future_predictor.parameters(), 1.0)
            opt_S.step()
            opt_F.step()

        # --- 验证 ---
        set_predictor.eval()
        future_predictor.eval()
        val_loss = 0.0
        with torch.no_grad():
            for Xv, y_fv, y_sv in val_loader:
                Xv, y_fv, y_sv = Xv.to(device), y_fv.to(device), y_sv.to(device)
                
                # 验证过程模拟真实预测流程：
                # 1. 先用一个初始猜测（如上一个时刻的设定温度）来预测未来温度
                y_set_init_guess_v = Xv[:, -1, 2].unsqueeze(-1).expand(-1, Xv.shape[1]).unsqueeze(-1)
                Xv_with_set_guess = torch.cat([Xv, y_set_init_guess_v], dim=2)
                y_future_pred_v = future_predictor(Xv_with_set_guess)
                
                # 2. 再用上一步预测出的未来温度，去预测设定温度
                y_future_pred_v_expanded = y_future_pred_v.unsqueeze(-1).expand(-1, Xv.shape[1]).unsqueeze(-1)
                Xv_with_future = torch.cat([Xv, y_future_pred_v_expanded], dim=2)
                y_set_pred_v = set_predictor(Xv_with_future)
                
                # 总损失是两个任务损失之和
                val_loss += mse_loss(y_set_pred_v, y_sv).item() + mse_loss(y_future_pred_v, y_fv).item()
        
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        print(f"Epoch {epoch+1}/{epochs} | Val Loss={avg_val_loss:.6f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            wait = 0
            torch.save(set_predictor.state_dict(), "best_set_predictor.pth")
            torch.save(future_predictor.state_dict(), "best_future_predictor.pth")
            print(f"New best model saved with validation loss: {best_val_loss:.6f}")
        else:
            wait += 1
            if wait >= early_stop_patience:
                print("Early stopping.")
                break


# ===================== 工具函数 (无修改) =====================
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
    plt.show()

# ===================== 主程序 =====================
if __name__ == "__main__":
    file_path = r"C:\\Users\\ZAK\\Desktop\\set2.xlsx"
    df = pd.read_excel(file_path)
    df.columns = ['ID', 'Hour', '室外温度', '室内温度', '设定温度', '送风温度', '送风速度', '室内实际温度Y']
    # 创建一个新特征: (室内温度 - 设定温度)的正值 / 10，表示偏离设定值的程度
    df['温差特征'] = (df['室内温度'] - df['设定温度']).clip(lower=0) / 10
    
    # X1-X6是输入特征, Y是未来温度的目标
    # '室外温度'(X1), '室内温度'(X2), '设定温度'(X3), '送风温度'(X4), '送风速度'(X5), '温差特征'(X6), '室内实际温度Y'(Y)
    feature_cols = ['室外温度', '室内温度', '设定温度', '送风温度', '送风速度', '温差特征', '室内实际温度Y'] 
    data = df[feature_cols].apply(pd.to_numeric, errors='coerce').values.astype(float)
    if np.isnan(data).any():
        print("数据中存在NaN值，正在使用前向填充和后向填充处理...")
        data = pd.DataFrame(data).fillna(method='ffill').fillna(method='bfill').values

    seq_len, batch_size, epochs, lr = 24, 32, 100, 2e-4
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    data_mean, data_std = data.mean(axis=0), data.std(axis=0)
    data_std[data_std == 0] = 1 # 防止除以零
    data_norm = (data - data_mean) / data_std

    dataset = TempDataset(data_norm, seq_len=seq_len)
    train_size, val_size = int(0.7 * len(dataset)), int(0.15 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    train_set, val_set, test_set = torch.utils.data.random_split(dataset, [train_size, val_size, test_size])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    # --- 【核心修改】实例化新的 TCCA-Former 模型 ---
    set_predictor = SetPointPredictor(input_dim=7).to(device)
    future_predictor = TCCAFormer(input_dim=7, hidden_dim=64, num_heads=4, 
                                  num_transformer_layers=2, tcn_kernel_size=3).to(device)

    opt_S = Adam(set_predictor.parameters(), lr=lr)
    opt_F = Adam(future_predictor.parameters(), lr=lr)
    mse_loss = nn.MSELoss()

    print("开始协同训练...")
    train_cooperative_symmetric(train_loader, val_loader,
                                set_predictor, future_predictor,
                                opt_S, opt_F, mse_loss, device, epochs=epochs, early_stop_patience=10)

    print("\n训练完成，加载最佳模型进行测试...")
    set_predictor.load_state_dict(torch.load("best_set_predictor.pth"))
    future_predictor.load_state_dict(torch.load("best_future_predictor.pth"))
    set_predictor.eval()
    future_predictor.eval()
    
    preds_future, trues_future, preds_set, trues_set = [], [], [], []

    with torch.no_grad():
        for X, y_f, y_s in test_loader:
            X, y_f, y_s = X.to(device), y_f.to(device), y_s.to(device)
            
            # --- 测试时模拟真实的两步预测流程 ---
            # 1. 使用最后一个时间步的设定温度作为初始猜测，来预测未来室内温度
            y_set_init_guess = X[:, -1, 2].unsqueeze(-1).expand(-1, X.shape[1]).unsqueeze(-1)
            X_with_set_guess = torch.cat([X, y_set_init_guess], dim=2)
            y_future_pred = future_predictor(X_with_set_guess)
            
            # 2. 将预测出的未来温度作为输入，来预测当前的设定温度
            y_future_pred_expanded = y_future_pred.unsqueeze(-1).expand(-1, X.shape[1]).unsqueeze(-1)
            X_with_future = torch.cat([X, y_future_pred_expanded], dim=2)
            y_set_pred = set_predictor(X_with_future)

            preds_future.extend(y_future_pred.cpu().numpy())
            trues_future.extend(y_f.cpu().numpy())
            preds_set.extend(y_set_pred.cpu().numpy())
            trues_set.extend(y_s.cpu().numpy())

    # 反归一化
    # 索引6对应 '室内实际温度Y'
    preds_future_real = inverse_transform(np.array(preds_future), data_mean[6], data_std[6])
    trues_future_real = inverse_transform(np.array(trues_future), data_mean[6], data_std[6])
    # 索引2对应 '设定温度'
    preds_set_real = inverse_transform(np.array(preds_set), data_mean[2], data_std[2])
    trues_set_real = inverse_transform(np.array(trues_set), data_mean[2], data_std[2])

    # --- 【修改】 计算 MAE 和 MSE ---
    mae_future = mean_absolute_error(trues_future_real, preds_future_real)
    mse_future = mean_squared_error(trues_future_real, preds_future_real)
    
    mae_set = mean_absolute_error(trues_set_real, preds_set_real)
    mse_set = mean_squared_error(trues_set_real, preds_set_real)

    print(f"\nTest MAE (未来室内温度): {mae_future:.4f}")
    print(f"Test MSE (未来室内温度): {mse_future:.4f}")
    print(f"Test MAE (当前设定温度): {mae_set:.4f}")
    print(f"Test MSE (当前设定温度): {mse_set:.4f}")

    # 设置matplotlib以支持中文显示
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    plot_predictions(trues_future_real, preds_future_real, title="未来室内温度预测 (TCCA-Former)", ylabel="温度 (°C)")
    plot_predictions(trues_set_real, preds_set_real, title="当前设定温度预测 (DA-RAU-F)", ylabel="温度 (°C)")