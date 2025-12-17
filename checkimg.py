import os
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data import DataLoader
import psutil
from pytorch_dcsaunet import LKLmodel
from datasets.blender_dataset import BlenderDataset
# 定义数据集路径和其他参数
data_dir = "data/blender"
batch_size = 32
num_workers = 4

# 实例化数据集
dataset = BlenderDataset(data_dir)

# 检查数据集文件路径和文件是否存在
for i in range(len(dataset)):
    try:
        sample = dataset[i]
        print(f"Sample {i} loaded successfully.")
    except Exception as e:
        print(f"Failed to load sample {i}. Error: {e}")

# 加载数据集到 DataLoader
data_loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=True)

memory = psutil.virtual_memory()
print(f"Total memory available: {memory.total / (1024 ** 3):.2f} GB")
print(f"Available memory: {memory.available / (1024 ** 3):.2f} GB")

# 检查数据预处理代码
for batch in data_loader:
    try:
        # 进行数据预处理
        # 注意：这里只是一个示例，你需要根据你的数据集和模型进行实际的预处理操作
        inputs, targets = batch['inputs'], batch['targets']
        # 在这里添加你的数据预处理代码
        print("Data preprocessing successful.")
    except Exception as e:
        print(f"Data preprocessing failed. Error: {e}")

# def check_image_shapes(folder_path):
#     # 获取文件夹中所有的 PNG 图片路径
#     image_paths = [os.path.join(folder_path, file) for file in os.listdir(folder_path) if file.endswith('.png')]
#
#     # 遍历图片并打印它们的尺寸
#     for image_path in image_paths:
#         image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
#         if image is not None:
#             print(f"Image: {image_path}, Shape: {image.shape}")
#         else:
#             print(f"Unable to read image: {image_path}")
#
# # 调用函数并传入文件夹路径
# folder_path = "data/asd/augmented_data"
# check_image_shapes(folder_path)
#
#
# def check_image_files(folder_path):
#     # 获取文件夹中所有的文件名
#     file_names = os.listdir(folder_path)
#
#     # 筛选出 PNG 格式的文件
#     png_files = [file for file in file_names if file.lower().endswith('.png')]
#
#     # 遍历每个 PNG 文件并检查是否可读
#     for png_file in png_files:
#         file_path = os.path.join(folder_path, png_file)
#         try:
#             # 尝试打开图像文件
#             img = Image.open(file_path)
#             img.verify()  # 验证图像文件的一致性
#             print(f"{png_file}: OK")
#         except (IOError, SyntaxError) as e:
#             # 如果图像文件无法打开，则打印错误信息
#             print(f"{png_file}: Error - {e}")
#
#
# # 指定要检查的文件夹路径
# folder_path = "data/asd/augmented_data"
#
# # 调用函数进行检查
# check_image_files(folder_path)


def process_images(folder_path, num_iterations):
    for i in range(num_iterations):
        for filename in os.listdir(folder_path):
            if filename.endswith('.png'):
                image_path = os.path.join(folder_path, filename)
                img = cv2.imread(image_path)
                if img is None:
                    print(f"Failed to load image: {image_path}")
                    print(f"Current iteration: {i+1}")
                    return
                else:
                    img = np.array(img).astype(np.float32)
                    img = np.transpose(img, (2, 0, 1))
                    # 在这里你可以执行其他操作，比如保存处理后的图像等
                    # 如果处理成功，可以继续进行下一步操作
                    print(f"Processed image: {filename}")

# 替换为你的图像文件夹路径和循环次数
folder_path = "data/blender/images"
num_iterations = 10
process_images(folder_path, num_iterations)
