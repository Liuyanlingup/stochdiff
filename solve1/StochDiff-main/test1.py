import torch
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from Stoch_Diff import StochDiff
from tools import IndividualScaler
from collections import OrderedDict

# -----------------------------
# 配置参数（根据训练保持一致）
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
window_size = 50       # 可根据需要调整
pred_length = 20
num_pred = 100
time_dim = 4           # 保持训练时的值
h_dim = 128
load_model_path = "sd_exchange_3.pt"  # 替换为你训练的模型路径

# -----------------------------
# 加载数据
# -----------------------------
test_data = np.load('weather3.npy')   # shape = (time_steps, 21)
x_dim = test_data.shape[1]
cond_dim = h_dim + time_dim

# -----------------------------
# 创建模型并加载权重
# -----------------------------
model = StochDiff(
    x_dim=x_dim,
    h_dim=h_dim,
    cond_dim=cond_dim,
    n_heads=4,
    dim_head=64,
    diff_dim=128,
    diff_steps=100,
    n_layers=1,
    device=device,
    pred_type='data'
)
model = model.to(device)

# 加载训练好的模型
model_state = torch.load(load_model_path)
# 如果模型是 DataParallel 保存的，需要处理 key
new_state_dict = OrderedDict()
for k, v in model_state.items():
    name = k[7:] if k.startswith('module.') else k
    new_state_dict[name] = v
model.load_state_dict(new_state_dict)
model.eval()

# -----------------------------
# 选择预测起始点
# -----------------------------
st = 192  # 可以根据你的数据长度调整
x_test = test_data[st:st + window_size + pred_length]
x_test = np.expand_dims(x_test, axis=0)   # batch=1
y_true = x_test.copy()

# -----------------------------
# 数据归一化
# -----------------------------
scaler = IndividualScaler(style='stand')
scaler.fit(x_test[:, :-pred_length, :])
x_test_scaled = scaler.transform(x_test)

obs = torch.from_numpy(x_test_scaled).float().to(device)
obs_rep = obs.repeat(num_pred, 1, 1)  # 重复 num_pred 次，用于采样

# -----------------------------
# 采样预测
# -----------------------------
with torch.no_grad():
    samp_bl = model.sample(obs_rep, window_size, pred_length, true_obs=False)
    samp_bl = samp_bl.detach().cpu().permute(1, 0, 2).numpy()  # shape = [batch, num_pred, x_dim]
    samp_bl = samp_bl.reshape(num_pred, 1, pred_length, x_dim)
    y_pred = np.array([scaler.inverse(samp_n) for samp_n in samp_bl])

    # 使用 GMM 取最大簇中心
    y_eval = np.zeros(y_pred.shape[1:])
    for ba in range(y_pred.shape[1]):
        for t in range(y_pred.shape[2]):
            y_bl = y_pred[:, ba, t, :]
            from sklearn.mixture import GaussianMixture
            gmm = GaussianMixture(n_components=3, random_state=33)
            gmm.fit(y_bl)
            label = gmm.predict(y_bl)
            largest_cluster_label = np.argmax(np.bincount(label))
            largest_cluster_center = gmm.means_[largest_cluster_label]
            y_eval[ba, t, :] = largest_cluster_center

# -----------------------------
# 可视化预测结果
# -----------------------------
sns.set_style("darkgrid", {'axes.grid': True})
fig, ax = plt.subplots(1, 1, figsize=(15, 10), dpi=300)

# 画原始观测值（窗口部分）
plt.plot(y_true[0, :, :], color='b', alpha=0.7, label='Real Time Series')

# 画预测结果
plt.plot(np.arange(window_size, window_size + pred_length), 
         np.squeeze(y_eval), color='r', alpha=0.8, label='StochDiff Prediction')

plt.legend(prop={'size': 15})
plt.xlabel("Time Step")
plt.ylabel("Feature Values")
plt.show()
