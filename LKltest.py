from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from pytorch_dcsaunet import DCSAU_Net
from types import SimpleNamespace
from typing import Dict
import torch
import torch.nn.functional as F
import torch.optim as optim
from time import time
import types
import torch.nn as nn
import networks.layers as layers
import networks.losses as LOSSES
from kornia.losses.depth_smooth import inverse_depth_smoothness_loss
from kornia.geometry.depth import depth_to_normals, depth_to_3d
from pytorch_dcsaunet.encoder import CSA
from networks.endodepth import ResnetAttentionEncoder, DepthDecoder
from networks.swin_transformer import SwinTransformer
from datasets.blender_dataset import BlenderDataset

# 假设数据存储在 /path/to/blender_data 目录下
data_path = "data/blender-duodenum-5-211126"

# 创建 BlenderDataset 对象
blender_dataset = BlenderDataset(data_path)

# 获取数据集的长度
dataset_length = len(blender_dataset)
print("Dataset length:", dataset_length)

# 获取第一个样本
sample = blender_dataset[0]
color_image = sample["color"]  # 获取彩色图像数据
depth_image = sample["depth"]  # 获取深度图像数据

# 打印图像数据的形状和类型
print("Color image shape:", color_image.shape)
print("Depth image shape:", depth_image.shape)

# 创建 DataLoader 对象用于批量加载数据
batch_size = 32
data_loader = DataLoader(blender_dataset, batch_size=batch_size, shuffle=True)

# 遍历数据加载器并获取一个批量数据
for batch in data_loader:
    batch_color_images = batch["color"]  # 获取一个批量的彩色图像数据
    batch_depth_images = batch["depth"]  # 获取一个批量的深度图像数据

    # 处理批量数据，例如将图像数据传递给模型进行训练等
    pass
