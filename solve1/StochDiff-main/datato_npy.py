import torch

# 替换为你的 .pt 文件路径
pt_file_path = "D://FZU//research//solve1//StochDiff-main//sd_ecochg_600.pt"  # 例如：save_model/sd_exchange_100.pt

# 加载 .pt 文件
state_dict = torch.load(pt_file_path, map_location="cpu")  # 用cpu加载，避免GPU占用

# 打印所有键值
print("=== 示例.pt 文件中的键值 ===")
for key in state_dict.keys():
    print(key)