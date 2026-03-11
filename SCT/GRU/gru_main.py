# import numpy as np
# import pandas as pd
# import torch
# import torch.nn as nn
# from torch.utils.data import Dataset, DataLoader
# from torch.optim import Adam
# from sklearn.metrics import mean_squared_error
# import math
# import matplotlib.pyplot as plt
# import os

# # ===================== 1. 数据集类 (与您保持一致) =====================
# class TempDataset(Dataset):
#     def __init__(self, data, seq_len=24):
#         self.seq_len = seq_len
#         self.X, self.y_future, self.y_set = self.create_sequences(data)

#     def create_sequences(self, data):
#         X, y_future, y_set = [], [], []
#         # 确保索引不越界
#         for i in range(len(data) - self.seq_len - 4):
#             seq_x = data[i:i + self.seq_len, 0:6]
#             # 目标是未来4小时后的室内温度 Y
#             target_future = data[i + self.seq_len + 4 - 1, 6] 
#             # 对应的设定温度是当前序列最后一个时间点的设定温度 X2
#             target_set = data[i + self.seq_len - 1, 2] 
#             X.append(seq_x)
#             y_future.append(target_future)
#             y_set.append(target_set)
#         return np.array(X), np.array(y_future), np.array(y_set)

#     def __len__(self):
#         return len(self.X)

#     def __getitem__(self, idx):
#         return (torch.tensor(self.X[idx], dtype=torch.float32),
#                 torch.tensor(self.y_future[idx], dtype=torch.float32),
#                 torch.tensor(self.y_set[idx], dtype=torch.float32))

# # ===================== 2. GRU 基线模型定义 =====================
# class GRUModel(nn.Module):
#     """
#     标准的 GRU 模型，用于未来温度预测。
#     输入一个 (batch, seq_len, 7) 的张量。
#     """
#     def __init__(self, input_dim=7, hidden_dim=64, num_layers=2, dropout=0.1):
#         super(GRUModel, self).__init__()
#         self.hidden_dim = hidden_dim
#         self.num_layers = num_layers
        
#         # 定义 GRU 层
#         # batch_first=True 使得输入/输出张量的形状为 (batch_size, seq_len, features)
#         self.gru = nn.GRU(
#             input_size=input_dim,
#             hidden_size=hidden_dim,
#             num_layers=num_layers,
#             batch_first=True,
#             dropout=dropout if num_layers > 1 else 0  # 只有多层时才在层间使用dropout
#         )
        
#         # 定义输出层
#         self.dropout_layer = nn.Dropout(dropout)
#         self.fc = nn.Linear(hidden_dim, 1)

#     def forward(self, x_combined):
#         """
#         前向传播。
#         输入 x_combined: (batch_size, seq_len, 7)
#         """
#         # 1. 初始化隐藏状态 (如果未使用)
#         # h_0 shape: (num_layers, batch_size, hidden_dim)
#         # h_0 = torch.zeros(self.num_layers, x_combined.size(0), self.hidden_dim, 
#         #                   device=x_combined.device)
#         # 传入 None 会自动使用全零初始化
        
#         # 2. GRU 前向传播
#         # gru_out shape: (batch_size, seq_len, hidden_dim)
#         # h_n shape: (num_layers, batch_size, hidden_dim)
#         gru_out, h_n = self.gru(x_combined, None)
        
#         # 3. 提取最后一个隐藏状态
#         # 我们使用最后一层 (索引-1) 的隐藏状态 h_n 来进行预测
#         # last_hidden_state shape: (batch_size, hidden_dim)
#         last_hidden_state = h_n[-1, :, :]
        
#         # 4. 通过 Dropout 和全连接层
#         out = self.dropout_layer(last_hidden_state)
#         out = self.fc(out)
        
#         # 5. 输出
#         # out shape: (batch_size, 1) -> (batch_size)
#         return out.squeeze(-1)

# # ===================== 3. 辅助函数 (工具 & 训练) =====================

# def inverse_transform(values, mean, std):
#     return values * std + mean

# def plot_predictions(trues, preds, title, ylabel, num_points=200):
#     plt.figure(figsize=(12, 6))
#     plt.plot(trues[:num_points], label="真实值", marker="o", markersize=3, alpha=0.7)
#     plt.plot(preds[:num_points], label="预测值", marker="x", markersize=3, linestyle="--", alpha=0.7)
#     plt.title(title, fontsize=16)
#     plt.xlabel("样本序号", fontsize=12)
#     plt.ylabel(ylabel, fontsize=12)
#     plt.legend()
#     plt.grid(True, which='both', linestyle='--', linewidth=0.5)
#     plt.tight_layout()
#     # plt.show() # 改为保存
#     plt.savefig(f"{title.replace(' ', '_').lower()}.png")
#     print(f"预测图已保存为: {title.replace(' ', '_').lower()}.png")


# def run_training(model, train_loader, val_loader, device, epochs=100, lr=2e-4, early_stop_patience=10):
#     """
#     标准的单模型训练循环
#     """
#     criterion = nn.MSELoss()
#     optimizer = Adam(model.parameters(), lr=lr)
    
#     best_val_loss = float('inf')
#     wait = 0
    
#     print(f"开始训练 {model.__class__.__name__}...")
    
#     for epoch in range(epochs):
#         model.train()
#         epoch_loss = 0.0
#         for batch_idx, (X, y_future, y_set) in enumerate(train_loader):
#             X, y_future, y_set = X.to(device), y_future.to(device), y_set.to(device)
#             seq_len = X.shape[1]

#             # --- 准备模型输入 (7个特征) ---
#             y_set_expanded = y_set.unsqueeze(-1).expand(-1, seq_len).unsqueeze(-1)
#             model_input = torch.cat([X, y_set_expanded], dim=2)

#             # --- 前向传播 ---
#             y_pred = model(model_input)
            
#             loss = criterion(y_pred, y_future)
            
#             # --- 反向传播 ---
#             optimizer.zero_grad()
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#             optimizer.step()
            
#             epoch_loss += loss.item()

#         # --- 验证 ---
#         model.eval()
#         val_loss = 0.0
#         with torch.no_grad():
#             for Xv, y_fv, y_sv in val_loader:
#                 Xv, y_fv, y_sv = Xv.to(device), y_fv.to(device), y_sv.to(device)
#                 seq_len_v = Xv.shape[1]
                
#                 # 准备输入
#                 y_sv_expanded = y_sv.unsqueeze(-1).expand(-1, seq_len_v).unsqueeze(-1)
#                 model_input_v = torch.cat([Xv, y_sv_expanded], dim=2)
                
#                 y_pred_v = model(model_input_v)
#                 val_loss += criterion(y_pred_v, y_fv).item()
        
#         avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        
#         if (epoch + 1) % 5 == 0:
#             print(f"Epoch {epoch+1}/{epochs} | Train Loss: {epoch_loss/len(train_loader):.6f} | Val Loss: {avg_val_loss:.6f}")

#         if avg_val_loss < best_val_loss:
#             best_val_loss = avg_val_loss
#             wait = 0
#             torch.save(model.state_dict(), f"best_{model.__class__.__name__}.pth")
#         else:
#             wait += 1
#             if wait >= early_stop_patience:
#                 print(f"验证损失在 {early_stop_patience} 个 epochs 内没有改善，提前停止。")
#                 break
                
#     print(f"训练完成。最佳验证损失: {best_val_loss:.6f}")
#     model.load_state_dict(torch.load(f"best_{model.__class__.__name__}.pth"))
#     return model


# # ===================== 4. 主程序入口 =====================
# if __name__ == "__main__":
    
#     # --- 1. 基本配置 ---
#     # !!! 修改为你本地的 .xlsx 文件路径 !!!
#     file_path = r"C:\\Users\\ZAK\\Desktop\\set2.xlsx"
    
#     if not os.path.exists(file_path):
#         print(f"错误: 找不到文件 '{file_path}'。")
#         print("请下载您上传的 set2.xlsx 文件，并将其放在此脚本相同的目录中，或者修改 file_path 变量为正确的路径。")
#     else:
#         seq_len, batch_size, epochs, lr = 24, 32, 100, 2e-4
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         print(f"Using device: {device}")

#         # --- 2. 加载和预处理数据 (与您保持一致) ---
#         print(f"正在从 {file_path} 加载数据...")
#         df = pd.read_excel(file_path)
#         # 使用您代码中的列名
#         df.columns = ['ID', 'Hour', '室外温度', '室内温度', '设定温度', '送风温度', '送风速度', '室内实际温度Y']
#         df['温差特征'] = (df['室内温度'] - df['设定温度']).clip(lower=0) / 10
        
#         feature_cols = ['室外温度', '室内温度', '设定温度', '送风温度', '送风速度', '温差特征', '室内实际温度Y']
#         data = df[feature_cols].apply(pd.to_numeric, errors='coerce').values.astype(float)
        
#         if np.isnan(data).any():
#             print("数据中存在NaN值，正在使用前向填充和后向填充处理...")
#             data = pd.DataFrame(data).fillna(method='ffill').fillna(method='bfill').values

#         data_mean, data_std = data.mean(axis=0), data.std(axis=0)
#         data_std[data_std == 0] = 1
#         data_norm = (data - data_mean) / data_std
#         print("数据加载和归一化完成。")

#         # --- 3. 创建数据集和加载器 ---
#         dataset = TempDataset(data_norm, seq_len=seq_len)
#         train_size, val_size = int(0.7 * len(dataset)), int(0.15 * len(dataset))
#         test_size = len(dataset) - train_size - val_size
        
#         # 为了可复现性，固定随机种子
#         torch.manual_seed(42)
#         train_set, val_set, test_set = torch.utils.data.random_split(dataset, [train_size, val_size, test_size])
        
#         train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
#         val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
#         test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
#         print(f"数据集拆分: 训练集 {train_size}, 验证集 {val_size}, 测试集 {test_size}")

#         # --- 4. 实例化 GRU 模型 ---
#         model_gru = GRUModel(
#             input_dim=7, 
#             hidden_dim=64,  # 您可以调整这些超参数
#             num_layers=2, 
#             dropout=0.1
#         ).to(device)

#         # --- 5. 训练模型 ---
#         model_gru = run_training(model_gru, train_loader, val_loader, device, epochs=epochs, lr=lr)

#         # --- 6. 在测试集上评估 ---
#         print("\n在测试集上评估最佳模型...")
#         model_gru.eval()
#         preds_future, trues_future = [], []
        
#         with torch.no_grad():
#             for X, y_f, y_s in test_loader:
#                 X, y_f, y_s = X.to(device), y_f.to(device), y_s.to(device)
#                 seq_len_test = X.shape[1]
                
#                 # 准备输入
#                 y_s_expanded = y_s.unsqueeze(-1).expand(-1, seq_len_test).unsqueeze(-1)
#                 model_input_test = torch.cat([X, y_s_expanded], dim=2)
                
#                 y_future_pred = model_gru(model_input_test)
                
#                 preds_future.extend(y_future_pred.cpu().numpy())
#                 trues_future.extend(y_f.cpu().numpy())

#         # --- 7. 反归一化并报告结果 ---
#         # 索引6对应 '室内实际温度Y'
#         preds_future_real = inverse_transform(np.array(preds_future), data_mean[6], data_std[6])
#         trues_future_real = inverse_transform(np.array(trues_future), data_mean[6], data_std[6])
        
#         rmse_future = math.sqrt(mean_squared_error(trues_future_real, preds_future_real))
#         print(f"\n=========================================")
#         print(f"GRU 模型 - 测试集 RMSE (未来室内温度): {rmse_future:.4f}")
#         print(f"=========================================")

#         # --- 8. 绘制结果图 ---
#         plt.rcParams['font.sans-serif'] = ['SimHei'] # 用于显示中文
#         plt.rcParams['axes.unicode_minus'] = False # 用于显示负号
        
#         plot_predictions(trues_future_real, preds_future_real, title="GRU 模型 未来室内温度预测", ylabel="温度 (°C)")


import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
# 【修改】 导入 mean_absolute_error 和 mean_squared_error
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

# ===================== 2. GRU 基线模型定义 =====================
class GRUModel(nn.Module):
    """
    标准的 GRU 模型，用于未来温度预测。
    输入一个 (batch, seq_len, 7) 的张量。
    """
    def __init__(self, input_dim=7, hidden_dim=64, num_layers=2, dropout=0.1):
        super(GRUModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # 定义 GRU 层
        # batch_first=True 使得输入/输出张量的形状为 (batch_size, seq_len, features)
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0  # 只有多层时才在层间使用dropout
        )
        
        # 定义输出层
        self.dropout_layer = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x_combined):
        """
        前向传播。
        输入 x_combined: (batch_size, seq_len, 7)
        """
        # 1. 初始化隐藏状态 (如果未使用)
        # h_0 shape: (num_layers, batch_size, hidden_dim)
        # h_0 = torch.zeros(self.num_layers, x_combined.size(0), self.hidden_dim, 
        #                   device=x_combined.device)
        # 传入 None 会自动使用全零初始化
        
        # 2. GRU 前向传播
        # gru_out shape: (batch_size, seq_len, hidden_dim)
        # h_n shape: (num_layers, batch_size, hidden_dim)
        gru_out, h_n = self.gru(x_combined, None)
        
        # 3. 提取最后一个隐藏状态
        # 我们使用最后一层 (索引-1) 的隐藏状态 h_n 来进行预测
        # last_hidden_state shape: (batch_size, hidden_dim)
        last_hidden_state = h_n[-1, :, :]
        
        # 4. 通过 Dropout 和全连接层
        out = self.dropout_layer(last_hidden_state)
        out = self.fc(out)
        
        # 5. 输出
        # out shape: (batch_size, 1) -> (batch_size)
        return out.squeeze(-1)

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
    # plt.show() # 改为保存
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
    
    print(f"开始训练 {model.__class__.__name__}...")
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for batch_idx, (X, y_future, y_set) in enumerate(train_loader):
            X, y_future, y_set = X.to(device), y_future.to(device), y_set.to(device)
            seq_len = X.shape[1]

            # --- 准备模型输入 (7个特征) ---
            y_set_expanded = y_set.unsqueeze(-1).expand(-1, seq_len).unsqueeze(-1)
            model_input = torch.cat([X, y_set_expanded], dim=2)

            # --- 前向传播 ---
            y_pred = model(model_input)
            
            loss = criterion(y_pred, y_future)
            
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
                y_sv_expanded = y_sv.unsqueeze(-1).expand(-1, seq_len_v).unsqueeze(-1)
                model_input_v = torch.cat([Xv, y_sv_expanded], dim=2)
                
                y_pred_v = model(model_input_v)
                val_loss += criterion(y_pred_v, y_fv).item()
        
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
    # !!! 修改为你本地的 .xlsx 文件路径 !!!
    file_path = r"C:\\Users\\ZAK\\Desktop\\set2.xlsx"
    
    if not os.path.exists(file_path):
        print(f"错误: 找不到文件 '{file_path}'。")
        print("请下载您上传的 set2.xlsx 文件，并将其放在此脚本相同的目录中，或者修改 file_path 变量为正确的路径。")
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
        
        # 为了可复现性，固定随机种子
        torch.manual_seed(42)
        train_set, val_set, test_set = torch.utils.data.random_split(dataset, [train_size, val_size, test_size])
        
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
        print(f"数据集拆分: 训练集 {train_size}, 验证集 {val_size}, 测试集 {test_size}")

        # --- 4. 实例化 GRU 模型 ---
        model_gru = GRUModel(
            input_dim=7, 
            hidden_dim=64,  # 您可以调整这些超参数
            num_layers=2, 
            dropout=0.1
        ).to(device)

        # --- 5. 训练模型 ---
        model_gru = run_training(model_gru, train_loader, val_loader, device, epochs=epochs, lr=lr)

        # --- 6. 在测试集上评估 ---
        print("\n在测试集上评估最佳模型...")
        model_gru.eval()
        preds_future, trues_future = [], []
        
        with torch.no_grad():
            for X, y_f, y_s in test_loader:
                X, y_f, y_s = X.to(device), y_f.to(device), y_s.to(device)
                seq_len_test = X.shape[1]
                
                # 准备输入
                y_s_expanded = y_s.unsqueeze(-1).expand(-1, seq_len_test).unsqueeze(-1)
                model_input_test = torch.cat([X, y_s_expanded], dim=2)
                
                y_future_pred = model_gru(model_input_test)
                
                preds_future.extend(y_future_pred.cpu().numpy())
                trues_future.extend(y_f.cpu().numpy())

        # --- 7. 反归一化并报告结果 ---
        # 索引6对应 '室内实际温度Y'
        preds_future_real = inverse_transform(np.array(preds_future), data_mean[6], data_std[6])
        trues_future_real = inverse_transform(np.array(trues_future), data_mean[6], data_std[6])
        
        # 【修改】 计算 MAE 和 MSE
        mae_future = mean_absolute_error(trues_future_real, preds_future_real)
        mse_future = mean_squared_error(trues_future_real, preds_future_real)
        
        print(f"\n=========================================")
        print(f"GRU 模型 - 测试集评估 (未来室内温度):")
        print(f"  MAE: {mae_future:.4f}")
        print(f"  MSE: {mse_future:.4f}")
        print(f"=========================================")

        # --- 8. 绘制结果图 ---
        plt.rcParams['font.sans-serif'] = ['SimHei'] # 用于显示中文
        plt.rcParams['axes.unicode_minus'] = False # 用于显示负号
        
        plot_predictions(trues_future_real, preds_future_real, title="GRU 模型 未来室内温度预测", ylabel="温度 (°C)")