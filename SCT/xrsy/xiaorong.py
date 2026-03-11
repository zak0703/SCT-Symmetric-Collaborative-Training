# ablation_experiments_fixed.py
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils import weight_norm
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

torch.autograd.set_detect_anomaly(True)

# ---------------- Dataset ----------------
class TempDataset(Dataset):
    def __init__(self, data, seq_len=24):
        self.seq_len = seq_len
        self.X, self.y_future, self.y_set = self.create_sequences(data)

    def create_sequences(self, data):
        X, y_future, y_set = [], [], []
        for i in range(len(data) - self.seq_len - 4):
            seq_x = data[i:i + self.seq_len, 0:6]  # 前6个为输入特征
            target_future = data[i + self.seq_len + 4 - 1, 6]  # 第7列为目标Y
            target_set = data[i + self.seq_len - 1, 2]  # 第3列为设定温度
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

# ---------------- SetPointPredictor (DA-RAU-F) ----------------
class SetPointPredictor(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=64, num_heads=4, dropout=0.1):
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
                keys_values = torch.stack(hidden_states, dim=1)  # (batch, t-1, hidden)
                attn_output, _ = self.multihead_attn(h_t.unsqueeze(1), keys_values, keys_values)
                h_hat = attn_output.squeeze(1)
            else:
                h_hat = h_tilde

            h_t = (1 - z_t) * h_t + z_t * ((1 - f_t) * h_tilde + f_t * h_hat)
            hidden_states.append(h_t)

        out = self.dropout(h_t)
        out = self.bn(out)
        return self.fc(out).squeeze(-1)

# ---------------- TCN / TCCA-Former (future predictor) ----------------
class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()

class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size=2, dropout=0.2):
        super(TemporalConvNet, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size-1) * dilation_size, dropout=dropout)]
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

class TCCAFormer(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=64, num_heads=4, num_transformer_layers=2,
                 tcn_channels=[64, 64], tcn_kernel_size=3, dropout=0.1):
        super(TCCAFormer, self).__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.tcn = TemporalConvNet(num_inputs=hidden_dim, num_channels=tcn_channels, kernel_size=tcn_kernel_size, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)

        self.cross_attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.fusion_norm = nn.LayerNorm(hidden_dim)
        self.fusion_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x_with_set_temp):
        x_embedded = self.input_proj(x_with_set_temp)
        tcn_input = x_embedded.permute(0, 2, 1)
        tcn_output = self.tcn(tcn_input)
        local_features = tcn_output.permute(0, 2, 1)
        global_features = self.transformer(x_embedded)
        fused_features, _ = self.cross_attention(query=global_features, key=local_features, value=local_features)
        fused_features = self.fusion_norm(global_features + fused_features)
        fused_features = self.fusion_dropout(fused_features)
        last_timestep_features = fused_features[:, -1, :]
        return self.fc(last_timestep_features).squeeze()

# ---------------- Baselines: Simple Transformer & GRU & DA-GRU ----------------
class SimpleTransformer(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=64, num_heads=4, num_layers=2, dropout=0.1):
        super(SimpleTransformer, self).__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        emb = self.input_proj(x)
        out = self.transformer(emb)
        last = out[:, -1, :]
        return self.fc(last).squeeze(-1)

class SimpleGRUPredictor(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=64, num_layers=1, dropout=0.1):
        super(SimpleGRUPredictor, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers>1 else 0.0)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        last = out[:, -1, :]
        return self.fc(last).squeeze(-1)

class DA_GRU(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=64, num_layers=1, dropout=0.1):
        super(DA_GRU, self).__init__()
        self.feature_att = nn.Sequential(nn.Linear(input_dim, input_dim), nn.Tanh(), nn.Linear(input_dim, input_dim))
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True, num_layers=num_layers)
        self.fc = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        att_scores = self.feature_att(x)
        att_weights = torch.softmax(att_scores, dim=-1)
        x_weighted = x * att_weights
        out, _ = self.gru(x_weighted)
        last = out[:, -1, :]
        last = self.dropout(last)
        return self.fc(last).squeeze(-1)

# ---------------- SCT Module ----------------
class SCTModule(nn.Module):
    def __init__(self, input_dim=6, hidden_dim=64, num_heads=4, num_layers=1, dropout=0.1):
        super(SCTModule, self).__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        h = self.input_proj(x)
        h = self.encoder(h)
        out = self.output_proj(h)
        return x + out

# ---------------- Training loop (cooperative symmetric) ----------------
def train_cooperative_symmetric(train_loader, val_loader,
                                set_predictor, future_predictor,
                                opt_S, opt_F, mse_loss, device, epochs=50,
                                consistency_weight_S=0.5, consistency_weight_F=0.5, 
                                early_stop_patience=10, save_prefix="exp"):
    best_val_loss = float('inf')
    wait = 0
    for epoch in range(epochs):
        set_predictor.train()
        future_predictor.train()
        for batch_idx, (X, y_future_real, y_set_real) in enumerate(train_loader):
            X, y_future_real, y_set_real = X.to(device), y_future_real.to(device), y_set_real.to(device)
            seq_len = X.shape[1]

            y_set_real_expanded = y_set_real.unsqueeze(-1).expand(-1, seq_len).unsqueeze(-1)  # (B, seq_len, 1)
            X_with_real_set = torch.cat([X, y_set_real_expanded], dim=2)  # (B, seq_len, 7)
            y_future_real_expanded = y_future_real.unsqueeze(-1).expand(-1, seq_len).unsqueeze(-1)
            X_with_real_future = torch.cat([X, y_future_real_expanded], dim=2)

            y_future_pred_from_real_set = future_predictor(X_with_real_set)
            y_set_pred_for_F = set_predictor(X_with_real_future).detach()
            y_set_pred_expanded = y_set_pred_for_F.unsqueeze(-1).expand(-1, seq_len).unsqueeze(-1)
            X_with_pred_set = torch.cat([X, y_set_pred_expanded], dim=2)
            y_future_pred_from_pred_set = future_predictor(X_with_pred_set)

            y_set_pred_from_real_future = set_predictor(X_with_real_future)
            y_future_pred_for_S = future_predictor(X_with_real_set).detach()
            y_future_pred_expanded = y_future_pred_for_S.unsqueeze(-1).expand(-1, seq_len).unsqueeze(-1)
            X_with_pred_future = torch.cat([X, y_future_pred_expanded], dim=2)
            y_set_pred_from_pred_future = set_predictor(X_with_pred_future)

            loss_S_accuracy = mse_loss(y_set_pred_from_real_future, y_set_real)
            loss_F_accuracy = mse_loss(y_future_pred_from_real_set, y_future_real)
            loss_consistency_for_S = mse_loss(y_set_pred_from_pred_future, y_set_pred_from_real_future.detach())
            loss_consistency_for_F = mse_loss(y_future_pred_from_pred_set, y_future_pred_from_real_set.detach())

            total_loss = (loss_S_accuracy + loss_F_accuracy +
                          consistency_weight_S * loss_consistency_for_S +
                          consistency_weight_F * loss_consistency_for_F)

            opt_S.zero_grad()
            opt_F.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(set_predictor.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(future_predictor.parameters(), 1.0)
            opt_S.step()
            opt_F.step()

        # Validation
        set_predictor.eval()
        future_predictor.eval()
        val_loss = 0.0
        with torch.no_grad():
            for Xv, y_fv, y_sv in val_loader:
                Xv, y_fv, y_sv = Xv.to(device), y_fv.to(device), y_sv.to(device)
                y_set_init_guess_v = Xv[:, -1, 2].unsqueeze(-1).expand(-1, Xv.shape[1]).unsqueeze(-1)
                Xv_with_set_guess = torch.cat([Xv, y_set_init_guess_v], dim=2)
                y_future_pred_v = future_predictor(Xv_with_set_guess)
                y_future_pred_v_expanded = y_future_pred_v.unsqueeze(-1).expand(-1, Xv.shape[1]).unsqueeze(-1)
                Xv_with_future = torch.cat([Xv, y_future_pred_v_expanded], dim=2)
                y_set_pred_v = set_predictor(Xv_with_future)
                val_loss += mse_loss(y_set_pred_v, y_sv).item() + mse_loss(y_future_pred_v, y_fv).item()

        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        print(f"[{save_prefix}] Epoch {epoch+1}/{epochs} | Val Loss={avg_val_loss:.6f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            wait = 0
            torch.save(set_predictor.state_dict(), f"best_{save_prefix}_set.pth")
            torch.save(future_predictor.state_dict(), f"best_{save_prefix}_future.pth")
        else:
            wait += 1
            if wait >= early_stop_patience:
                print(f"[{save_prefix}] Early stopping.")
                break
    return best_val_loss

# ---------------- Evaluate ----------------
def inverse_transform(values, mean, std):
    return values * std + mean

def evaluate_on_test(test_loader, set_predictor, future_predictor, device, data_mean, data_std):
    set_predictor.eval()
    future_predictor.eval()
    preds_future, trues_future, preds_set, trues_set = [], [], [], []
    with torch.no_grad():
        for X, y_f, y_s in test_loader:
            X, y_f, y_s = X.to(device), y_f.to(device), y_s.to(device)
            y_set_init_guess = X[:, -1, 2].unsqueeze(-1).expand(-1, X.shape[1]).unsqueeze(-1)
            X_with_set_guess = torch.cat([X, y_set_init_guess], dim=2)
            y_future_pred = future_predictor(X_with_set_guess)
            y_future_pred_expanded = y_future_pred.unsqueeze(-1).expand(-1, X.shape[1]).unsqueeze(-1)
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

    mae_future = mean_absolute_error(trues_future_real, preds_future_real)
    mse_future = mean_squared_error(trues_future_real, preds_future_real)
    mae_set = mean_absolute_error(trues_set_real, preds_set_real)
    mse_set = mean_squared_error(trues_set_real, preds_set_real)
    return {
        'mae_future': mae_future, 'mse_future': mse_future,
        'mae_set': mae_set, 'mse_set': mse_set
    }

# ---------------- Run Ablation ----------------
def run_ablation(file_path, seq_len=24, batch_size=32, epochs=30, lr=2e-4, device=None):
    df = pd.read_excel(file_path)
    df.columns = ['ID', 'Hour', '室外温度', '室内温度', '设定温度', '送风温度', '送风速度', '室内实际温度Y']
    df['温差特征'] = (df['室内温度'] - df['设定温度']).clip(lower=0) / 10
    feature_cols = ['室外温度', '室内温度', '设定温度', '送风温度', '送风速度', '温差特征', '室内实际温度Y']
    data = df[feature_cols].apply(pd.to_numeric, errors='coerce').values.astype(float)
    if np.isnan(data).any():
        data = pd.DataFrame(data).fillna(method='ffill').fillna(method='bfill').values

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

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    configs = []
    configs.append(("transformer_only",
                    lambda: SimpleTransformer(input_dim=7).to(device),
                    lambda: SimpleTransformer(input_dim=7).to(device),
                    False))
    configs.append(("TCCA-Former",
                    lambda: SetPointPredictor(input_dim=7).to(device),
                    lambda: TCCAFormer(input_dim=7, hidden_dim=64, num_heads=4, num_transformer_layers=2, tcn_kernel_size=3).to(device),
                    False))
    configs.append(("GRU_only",
                    lambda: SimpleGRUPredictor(input_dim=7).to(device),
                    lambda: SimpleGRUPredictor(input_dim=7).to(device),
                    False))
    configs.append(("DA-GRU",
                    lambda: DA_GRU(input_dim=7).to(device),
                    lambda: SimpleGRUPredictor(input_dim=7).to(device),
                    False))
    configs.append(("SCT_Transformer_GRU",
                    lambda: SimpleGRUPredictor(input_dim=7).to(device),
                    lambda: SimpleTransformer(input_dim=7).to(device),
                    True))
    configs.append(("SCT_TCCA_DA-GRU",
                    lambda: DA_GRU(input_dim=7).to(device),
                    lambda: TCCAFormer(input_dim=7, hidden_dim=64, num_heads=4, num_transformer_layers=2, tcn_kernel_size=3).to(device),
                    True))

    results = {}
    for (name, set_factory, fut_factory, use_sct) in configs:
        print("\n========== Running experiment:", name, "==========")
        sct = SCTModule(input_dim=6, hidden_dim=64, num_heads=4, num_layers=1).to(device) if use_sct else None

        set_model = set_factory()
        fut_model = fut_factory()

        if sct is not None:
            class WithSCTWrapper(nn.Module):
                def __init__(self, base_model, sct_module):
                    super().__init__()
                    self.base = base_model
                    self.sct = sct_module

                def forward(self, x_with_extra):
                    # x_with_extra: (B, seq_len, 7)
                    x_raw = x_with_extra[:, :, :6]  # (B, seq_len, 6)
                    x_enh = self.sct(x_raw)  # (B, seq_len, 6)
                    extra_col = x_with_extra[:, :, 6:]  # (B, seq_len, 1)
                    x_new = torch.cat([x_enh, extra_col], dim=2)  # (B, seq_len, 7)
                    return self.base(x_new)
            set_model = WithSCTWrapper(set_model, sct).to(device)
            fut_model = WithSCTWrapper(fut_model, sct).to(device)

        opt_S = Adam(set_model.parameters(), lr=lr)
        opt_F = Adam(fut_model.parameters(), lr=lr)
        mse_loss = nn.MSELoss()

        train_cooperative_symmetric(train_loader, val_loader,
                                    set_model, fut_model,
                                    opt_S, opt_F, mse_loss, device,
                                    epochs=epochs, early_stop_patience=10,
                                    save_prefix=name)

        # 尝试加载最佳模型
        best_set_path = f"best_{name}_set.pth"
        best_fut_path = f"best_{name}_future.pth"
        if os.path.exists(best_set_path):
            set_model.load_state_dict(torch.load(best_set_path, map_location=device))
        if os.path.exists(best_fut_path):
            fut_model.load_state_dict(torch.load(best_fut_path, map_location=device))

        metrics = evaluate_on_test(test_loader, set_model, fut_model, device, data_mean, data_std)
        print(f"[{name}] Test MAE future: {metrics['mae_future']:.4f}, MSE future: {metrics['mse_future']:.4f}")
        print(f"[{name}] Test MAE set:    {metrics['mae_set']:.4f}, MSE set:    {metrics['mse_set']:.4f}")
        results[name] = metrics

    return results

if __name__ == "__main__":
    file_path = r"C:\\Users\\ZAK\\Desktop\\set2.xlsx"  # 请按需修改
    # 小规模 smoke-test 请先把 epochs 改为 3 或 5；完整实验再使用较大 epochs
    results = run_ablation(file_path, seq_len=24, batch_size=32, epochs=10, lr=2e-4)
    print("\nAll experiments finished. Summary:")
    for k, v in results.items():
        print(k, v)
