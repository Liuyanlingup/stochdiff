import pandas as pd
import os

# -------------------------- 填写正确的文件路径 --------------------------
file1_path = "D:/FZU/research/data/mpi_roof_2022a.csv"  # 第一个文件路径
file2_path = "D:/FZU/research/data/mpi_roof_2022b.csv"  # 第二个文件路径（根据实际文件名修改）
output_path = "D:/FZU/research/data/Weather3.csv"  # 合并后保存路径
# -------------------------------------------------------------------------------

# 验证文件是否存在
if not os.path.exists(file1_path):
    print(f"错误：第一个文件不存在！路径：{file1_path}")
    exit()
if not os.path.exists(file2_path):
    print(f"错误：第二个文件不存在！路径：{file2_path}")
    exit()

# 读取文件（自动尝试常见编码）
try:
    df1 = pd.read_csv(file1_path, encoding='gbk')
    df2 = pd.read_csv(file2_path, encoding='gbk')
    print("用gbk编码读取文件成功！")
except UnicodeDecodeError:
    df1 = pd.read_csv(file1_path, encoding='latin-1')
    df2 = pd.read_csv(file2_path, encoding='latin-1')
    print("用latin-1编码读取文件成功！")

# 处理时间列：生成“Time Serie”后，直接删除原始“Date Time”列
df1["Time Serie"] = pd.to_datetime(df1["Date Time"], format="%d.%m.%Y %H:%M:%S")
df2["Time Serie"] = pd.to_datetime(df2["Date Time"], format="%d.%m.%Y %H:%M:%S")
df1 = df1.drop(columns=["Date Time"])  # 删除原始“Date Time”列
df2 = df2.drop(columns=["Date Time"])  # 删除原始“Date Time”列

# 按时间排序
df1_sorted = df1.sort_values("Time Serie").reset_index(drop=True)
df2_sorted = df2.sort_values("Time Serie").reset_index(drop=True)

# 合并文件（保留所有数据，包括重复）
combined_df = pd.concat([df1_sorted, df2_sorted], ignore_index=True)

# 关键：将“Time Serie”列调整到第一列
# 1. 提取所有列名，把“Time Serie”移到最前面
cols = ["Time Serie"] + [col for col in combined_df.columns if col != "Time Serie"]
# 2. 按新的列顺序重新排列DataFrame
combined_df = combined_df[cols]

# 查找并打印重复的时间戳
duplicate_times = combined_df[combined_df.duplicated("Time Serie", keep=False)]  # 保留所有重复行
if len(duplicate_times) > 0:
    # 按时间戳分组，统计重复次数
    duplicate_counts = duplicate_times.groupby("Time Serie").size().reset_index(name="重复次数")
    print("\n===== 发现重复时间戳 =====")
    print(duplicate_counts)  # 打印每个重复时间戳及其重复次数
    # 保存所有重复行到CSV（同样保证“Time Serie”在第一列）
    duplicate_times = duplicate_times[cols]  # 重复行也按新列顺序排列
    duplicate_times.to_csv("重复时间戳详细数据.csv", index=False, encoding='utf-8')
    print(f"\n所有重复行已保存到：重复时间戳详细数据.csv")
else:
    print("\n没有发现重复的时间戳！")

# 保存合并文件（“Time Serie”在第一列，无“Date Time”列）
combined_df.to_csv(output_path, index=False, encoding='utf-8')

# 打印合并结果
print(f"\n合并完成！（已删除'Date Time'列，'Time Serie'列在第一列）")
print(f"合并后数据总行数：{len(combined_df)}")
print(f"时间范围：{combined_df['Time Serie'].min()} ~ {combined_df['Time Serie'].max()}")
print(f"合并后列顺序（前5列）：{list(combined_df.columns[:5])}")  # 打印前5列，确认“Time Serie”在第一列
print(f"合并文件保存路径：{output_path}")