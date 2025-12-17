# import cv2
# import numpy as np
# import torch
# import matplotlib.pyplot as plt
# def preprocess_image(img):
#     """
#     对图像进行预处理，将其转换为PyTorch张量格式。
#
#     Args:
#         img (numpy.ndarray): 输入的图像，数据类型为 numpy 数组。
#
#     Returns:
#         torch.Tensor: 经过预处理后的图像，数据类型为 PyTorch 张量。
#     """
#     # 将图像转换为 float32 类型的 numpy 数组
#     img = np.array(img).astype(np.float32)
#
#     # 将通道维度放在第一个维度
#     img = np.transpose(img, (2, 0, 1))
#
#     # 将 numpy 数组转换为 PyTorch 张量
#     img = torch.tensor(img)
#
#     # 在第一个维度上添加一个批次维度
#     img = img.unsqueeze(0)
#
#     return img
#
# img = cv2.imread("data/blender-duodenum-5-211126/imgs/1186.png")
#
# # 进行预处理
# processed_img = preprocess_image(img)
#
# batch_size = processed_img.size(0)
# fig, axs = plt.subplots(1, batch_size, figsize=(15, 5))
#
# img = processed_img.squeeze(0).permute(1, 2, 0).cpu().numpy()
# print(img)
# img = img.astype(int)
#
# # 显示图像
# plt.imshow(img)
# plt.axis('off')
# plt.show()






from networks.metrics import compute_depth_metrics
import os
import torch
import numpy as np
from PIL import Image
import pandas as pd
from torchvision import transforms
import matplotlib.pyplot as plt
# def load_depth_files(folder):
#     """
#     加载深度文件夹中的所有.npy文件或.jpg文件
#     """
#     depth_tensors = []
#     for filename in os.listdir(folder):
#         if filename.endswith(".npy"):
#             # 加载.npy文件
#             depth_data = np.load(os.path.join(folder, filename))
#             # 将深度数据转换为PyTorch张量
#             depth_tensor = torch.from_numpy(depth_data)
#             depth_tensors.append(depth_tensor)
#         elif filename.endswith(".jpg") or filename.endswith(".jpeg") or filename.endswith(".png") or filename.endswith(".tiff"):
#             # 加载.jpg文件
#             img = Image.open(os.path.join(folder, filename))
#             # 转换为灰度图像，并将像素值归一化到[0, 1]
#             depth_tensor = torch.tensor(np.array(img.convert('L')) / 255.0, dtype=torch.float32)
#             depth_tensors.append(depth_tensor)
#     return depth_tensors


def load_depth_filesnpy(folder):
    depth_tensors = []
    min_depth = float('inf')
    max_depth = float('-inf')

    for filename in os.listdir(folder):
        if filename.endswith(".npy"):
            depth_data = np.load(os.path.join(folder, filename))
            # 计算最小值和最大值
            min_depth = min(min_depth, np.min(depth_data))
            max_depth = max(max_depth, np.max(depth_data))
            # 将深度数据转换为 PyTorch 张量并进行归一化处理
            normalized_depth_data = (depth_data - min_depth) / (max_depth - min_depth)
            depth_tensor = torch.tensor(normalized_depth_data, dtype=torch.float32)
            depth_tensors.append(depth_tensor)

    return depth_tensors

#
# def load_depth_filesjpg(folder, device):
#     depth_tensors = []
#     for filename in os.listdir(folder):
#         if filename.endswith(".jpg"):
#             img = Image.open(os.path.join(folder, filename)).convert('L')
#             # print(img.size)
#             img_array = np.array(img)  # 将 PIL 图像转换为 NumPy 数组
#             # print(img_array.shape,'llllllllllllllll')
#             # 计算每个图片的最大最小值
#             min_depth = np.min(img_array)
#             max_depth = np.max(img_array)
#             print(img_array - min_depth,max_depth-min_depth,min_depth,'llklklklklovebro')
#             # 将深度数据转换为 PyTorch 张量并进行归一化处理
#             depth_tensor = torch.tensor((img_array - min_depth) / (max_depth - min_depth), device=device)
#             # print(depth_tensor.shape,'cccccccccccc')
#             depth_tensors.append(depth_tensor)
#     return depth_tensors
#
# def load_depth_filespng(folder, device):
#     depth_tensors = []
#     for filename in os.listdir(folder):
#         if filename.endswith(".png"):
#             img = Image.open(os.path.join(folder, filename))
#             img_array = np.array(img)  # 将 PIL 图像转换为 NumPy 数组
#             # 计算每个图片的最大最小值
#             min_depth = np.min(img_array)
#             max_depth = np.max(img_array)
#             # 将深度数据转换为 PyTorch 张量并进行归一化处理
#             print(img_array - min_depth,max_depth-min_depth,min_depth)
#             depth_tensor = torch.tensor((img_array - min_depth) / (max_depth - min_depth), device=device)
#             depth_tensors.append(depth_tensor)
#     return depth_tensors
#


def load_depth_filesjpg(folder, device):
    depth_tensors = []

    for filename in os.listdir(folder):
        if filename.endswith(".jpg"):
            img = Image.open(os.path.join(folder, filename)).convert('L')
            img_array = np.array(img)

            # 计算每个图片的中值
            median_depth = np.median(img_array)

            # 将深度数据转换为 PyTorch 张量并进行归一化处理
            depth_tensor = torch.tensor(img_array / median_depth, dtype=torch.float32, device=device)

            depth_tensors.append(depth_tensor)

    return depth_tensors

def load_depth_filespng(folder, device):
    depth_tensors = []

    for filename in os.listdir(folder):
        if filename.endswith(".png"):
            img = Image.open(os.path.join(folder, filename))
            img_array = np.array(img)

            # 计算每个图片的中值
            median_depth = np.median(img_array)

            # 将深度数据转换为 PyTorch 张量并进行归一化处理
            depth_tensor = torch.tensor(img_array / median_depth, dtype=torch.float32, device=device)


            depth_tensors.append(depth_tensor)

    return depth_tensors
# 在使用这些函数时，传入你的GPU设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# def load_depth_files(folder):
#     """
#     加载深度文件夹中的所有.npy文件、.jpg文件、.jpeg文件、.png文件或者.tiff文件
#     """
#     depth_tensors = []
#     for filename in os.listdir(folder):
#         if filename.endswith((".npy", ".jpg", ".jpeg", ".png", ".tiff", ".tif")):
#             if filename.endswith(".npy"):
#                 # 加载.npy文件
#                 depth_data = np.load(os.path.join(folder, filename))
#                 # 将深度数据转换为PyTorch张量
#                 depth_tensor = torch.from_numpy(depth_data)
#                 depth_tensors.append(depth_tensor)
#             elif filename.endswith((".jpg", ".jpeg", ".png")):
#                 # 加载图像文件
#                 img = Image.open(os.path.join(folder, filename))
#                 # 转换为灰度图像，并将像素值归一化到[0, 1]
#                 depth_tensor = torch.tensor(np.array(img.convert('L')) / 255.0, dtype=torch.float32)
#                 depth_tensors.append(depth_tensor)
#             else:  # 处理TIFF文件
#                 # 加载TIFF文件
#                 img = Image.open(os.path.join(folder, filename))
#                 # 将TIFF图像数据转换为PyTorch张量
#                 depth_data = np.array(img).astype(np.float32)
#                 depth_tensor = torch.tensor(depth_data, dtype=torch.float32)
#                 depth_tensors.append(depth_tensor)
#     return depth_tensors

gt_depth_folder = "data/deepcolortest/gtdeep/T3320"
pred_depth_folder = "output"

# 加载地面真实深度文件夹和预测深度文件夹中的所有深度文件
# gt_depth_tensors = load_depth_filesnpy(gt_depth_folder)
gt_depth_tensors = load_depth_filespng(gt_depth_folder,device)
pred_depth_tensors = load_depth_filesjpg(pred_depth_folder,device)

data = []
# # 计算每个深度文件对应的评价指标
# for gt_depth, pred_depth in zip(gt_depth_tensors, pred_depth_tensors):
#     # 计算评价指标
#     metrics = compute_depth_metrics(gt_depth, pred_depth)
#
#     # 打印评价指标
#     for key, value in metrics.items():
#         print(f"{key}: {value.item()}")


for filename, gt_depth, pred_depth in zip(os.listdir(gt_depth_folder), gt_depth_tensors, pred_depth_tensors):

    # 计算评价指标
    metrics = compute_depth_metrics(gt_depth, pred_depth)

    # 存储文件名和评价指标到列表中
    row = {"Filename": filename}
    for key, value in metrics.items():
        # 将数值转换为浮点数
        row[key] = value.item()
    data.append(row)

# 创建 DataFrame
df = pd.DataFrame(data)

# 保存到 Excel 文件
excel_file = "depth_metrics.xlsx"
df.to_excel(excel_file, index=False)
print(f"评价指标已保存到 {excel_file} 文件中。")

