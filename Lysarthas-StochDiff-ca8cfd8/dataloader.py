# import numpy as np
# import pandas as pd
# from torch.utils.data import Dataset
# from tools import IndividualScaler, TimeFeature
#
#
# class TimeSeriesDataset(Dataset):
#     def __init__(self, data):
#         self.data = data
#
#     def __len__(self):
#         return len(self.data)
#
#     def __getitem__(self, index):
#         return self.data[index]
#
#
# class RegDataset(Dataset):
#     def __init__(self, ts_set, lag_set, time_set):
#         self.ts_set = ts_set
#         self.lag_set = lag_set
#         self.time_set = time_set
#
#     def __len__(self):
#         return len(self.ts_set)
#
#     def __getitem__(self, index):
#         return self.ts_set[index], self.lag_set[index], self.time_set[index]
#
# def load_dataset(ws_size, predict_len=10, scale_sty='stand', training = True):
#     np.random.seed(0)
#     df = pd.read_csv('exchange.csv')
#     all_data = df.to_numpy()[:, 1:].astype(np.float32)
#     time_serie = df['Time Serie']
#     time_feat = TimeFeature(f_type='T')
#     time_emb = time_feat.get_features(data=time_serie, freq=['year','month','day'], dayfirst=False)
#     split_idx = int(all_data.shape[0]*0.7)
#     train_set = all_data[:split_idx]
#     test_set = all_data[split_idx:]
#     train_time = time_emb[:split_idx]
#     test_time = time_emb[split_idx:]
#     X_train, X_test = [], []
#     if training:
#         for j in range(len(train_set)-ws_size):
#             x = train_set[j:j+ws_size]
#             if (x.sum(axis=0) == 0).any():
#                 continue
#             t = train_time[j:j+ws_size]
#             X_train.append(np.concatenate([x, t], axis=-1))
#         scaler = IndividualScaler(style=scale_sty)
#         X_train = scaler.fit_transform(X_train)
#         return TimeSeriesDataset(X_train)
#     else:
#         for j in range(test_set.shape[0]-ws_size-predict_len):
#             x = test_set[j:j+ws_size+predict_len]
#             if (x.sum(axis=0) == 0).any():
#                 continue
#             t = test_time[j:j+ws_size+predict_len]
#             X_test.append(np.concatenate([x, t], axis=-1))
#         return TimeSeriesDataset(X_test)
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from tools import IndividualScaler, TimeFeature
import os


# for heterogeneous time series
class TimeSeriesDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]


# for regular time series
class LaggedDataset(Dataset):
    def __init__(self, ts_set, lag_set, time_set):
        self.ts_set = ts_set
        self.lag_set = lag_set
        self.time_set = time_set

    def __len__(self):
        return len(self.ts_set)

    def __getitem__(self, index):
        return self.ts_set[index], self.lag_set[index], self.time_set[index]

predict_len=144
# ✅ 修改后的加载函数，用于气象数据 Weather3.csv
def load_dataset(ws_size, predict_len=144, scale_sty='stand', training=True, data_path='Weather3.csv'):
    np.random.seed(0)

    # 支持相对或绝对路径
    if not os.path.isabs(data_path):
        data_path = os.path.join(os.path.dirname(__file__), data_path)

    # 尝试自动判断分隔符和编码
    try:
        df = pd.read_csv(data_path, encoding='utf-8', sep=',')
    except UnicodeDecodeError:
        df = pd.read_csv(data_path, encoding='gbk', sep='\t')

    # 确保时间列存在
    if 'Time Serie' not in df.columns:
        for col in df.columns:
            if 'time' in col.lower() or 'date' in col.lower():
                df = df.rename(columns={col: 'Time Serie'})
                break
    if 'Time Serie' not in df.columns:
        raise ValueError("CSV 文件必须包含时间列 (Time Serie)。")

    # ✅ 修改时间格式为 2022-01-01 00:10:00
    df['Time Serie'] = pd.to_datetime(df['Time Serie'], format='%Y-%m-%d %H:%M:%S', errors='coerce')

    if df['Time Serie'].isnull().any():
        print("⚠️ 有些时间格式未成功解析，已自动删除这些行。")
        print(df.loc[df['Time Serie'].isnull(), 'Time Serie'].head())  # 可选：打印出错的行
        df = df.dropna(subset=['Time Serie'])

    # ✅ 输出调试信息
    print("✅ 数据加载成功，形状：", df.shape)
    print("✅ 列名：", df.columns)
    print("✅ 时间列前几项：", df['Time Serie'].head())

    # 提取数值特征矩阵
    all_data = df.drop(columns=['Time Serie']).to_numpy().astype(np.float32)

    # 时间特征嵌入（包含小时、分钟信息）
    time_feat = TimeFeature(f_type='T')
    time_emb = time_feat.get_features(
        data=df['Time Serie'],
        freq=['year', 'month', 'day', 'hour', 'minute'],
        dayfirst=False
    )

    # 划分训练 / 测试集（7:3）
    split_idx = int(all_data.shape[0] * 0.7)
    train_set, test_set = all_data[:split_idx], all_data[split_idx:]
    train_time, test_time = time_emb[:split_idx], time_emb[split_idx:]

    # 数据窗口化
    X_train, X_test = [], []
    if training:
        for j in range(len(train_set) - ws_size):
            x = train_set[j:j + ws_size]
            if (x.sum(axis=0) == 0).any():
                continue
            t = train_time[j:j + ws_size]
            X_train.append(np.concatenate([x, t], axis=-1))
        scaler = IndividualScaler(style=scale_sty)
        X_train = scaler.fit_transform(X_train)
        return TimeSeriesDataset(X_train)
    else:
        for j in range(test_set.shape[0] - ws_size - predict_len):
            x = test_set[j:j + ws_size + predict_len]
            if (x.sum(axis=0) == 0).any():
                continue
            t = test_time[j:j + ws_size + predict_len]
            X_test.append(np.concatenate([x, t], axis=-1))
        return TimeSeriesDataset(X_test)

if __name__ == "__main__":
    dataset = load_dataset(ws_size=10, training=True, data_path='Weather3.csv')
    print("✅ 数据集长度：", len(dataset))
