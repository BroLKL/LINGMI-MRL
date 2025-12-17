# import cv2
# import argparse
# import numpy as np
# from tqdm import tqdm
# import torch
# import torchvision.transforms as tfm
# from pathlib import Path
# from geometry.camera import CameraModel, DepthBackprojD
# import torchvision.transforms as tfm
# from torchvision.datasets.folder import pil_loader
# # from tools.trainers.endodepth import plEndoDepth
# from tools.visualize import visual_depth, visual_rgb
# from tools.o3d_visual import np6d_o3d_color, o3d
# import json
# from pytorch_dcsaunet import LKLmodel
# import matplotlib.pyplot as plt
# parser = argparse.ArgumentParser(
#         description='Function to estimate depth maps of single or multiple images using an Endo-Depth model.')
# parser.add_argument('--config', type=str, help='path to config json', required=True)
# from tools.trainers.endodepth import plEndoDepth
# from tools.options.endodepth import EndoDepthOptions
# from torch.utils.data import DataLoader
# import pytorch_lightning as pl
# from pytorch_lightning.callbacks.early_stopping import EarlyStopping
# from pytorch_lightning.callbacks import ModelCheckpoint
# from lightning.pytorch.loggers import TensorBoardLogger
# import json
# import torch
# from pytorch_dcsaunet import LKLmodel
# import cv2
#
# from PIL import Image
#
# # 将PyTorch张量转换为numpy数组
# def tensor_to_numpy(tensor):
#     return tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
#
#
#
#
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
#
# options = EndoDepthOptions()
# options.parser.add_argument('--config', type=str, help='path to config json', required=True)
# def predict(args):
#
#     path = Path(args.log_path)
#     ckpt = [f for f in (path / "checkpoints").glob("*.ckpt")]
#     if len(ckpt) <= 0:
#         raise RuntimeError("len(ckpt) <= 0")
#     ckpt = str(ckpt[-1])
#     hpam = path / "hparams.yaml"
#     # Load model
#     model = LKLmodel.MyPLModel.load_from_checkpoint(
#         ckpt,
#         test=True,
#         hparams_file=str(hpam),
#         map_location="cuda").cuda()
#
#     # Load camera
#     H, W = model.options.height, model.options.width
#     cam = CameraModel(args.intrinsic_path)
#     backproj = DepthBackprojD(H, W, cam.IK, cam.rd, cam.td)
#     transform = tfm.Compose([
#         tfm.ToTensor(),
#         tfm.Resize((H, W)),
#     ])
#
#     images = Path(args.image_path)
#     if images.is_dir():
#         iter = tqdm(images.glob("*.png"))
#     else:
#         iter = tqdm([images])
#
#     with torch.no_grad():
#         for file in iter:
#             # PREPROCESS
#
#             colors = pil_loader(file)
#             color = transform(colors)[None].to("cuda")
#             colorl = preprocess_image(colors)
#             color_np = colorl.squeeze(0).permute(1, 2, 0).cpu().numpy()
#             colorl = transform(color_np)[None].to("cuda")
#
#             # color = preprocess_image(color)
#             depth = model.forward(colorl)
#
#
#
#             # VISUALIZE
#             pc = backproj.forward(depth).to("cuda")
#             pc_col = torch.cat([pc[:, 0, :3], color], dim=1)
#             pcd = np6d_o3d_color(pc_col.detach().cpu().view(6, -1).T.contiguous().numpy())
#
#             if args.output_path is not None:
#                 outpath = Path(args.output_path).expanduser()
#                 if not outpath.exists():
#                     import os
#                     os.makedirs(outpath)
#
#                 f = file.stem
#                 src = visual_rgb(color, show=False)
#                 fname = '{}/{}.png'.format(outpath, f)
#                 cv2.imwrite(fname, src)
#                 img = visual_depth(depth, show=False)
#                 fname = '{}/{}.jpg'.format(outpath, f)
#                 cv2.imwrite(fname, img)
#                 fname = '{}/{}.npy'.format(outpath, f)
#                 np.save(fname, depth.cpu().numpy())
#                 fname = '{}/{}.ply'.format(outpath, f)
#                 o3d.io.write_point_cloud(fname, pcd, write_ascii=True)
#
#             if args.show:
#                 o3d.visualization.draw_geometries([pcd], width=640, height=480)
#
#
# if __name__ == "__main__":
#     args = parser.parse_args()
#     args_dict = vars(args)
#     with open(args.config, 'r') as config_file:
#         args_dict.update(json.load(config_file))
#     predict(args)


import cv2
import argparse
import numpy as np
from tqdm import tqdm
import torch
import torchvision.transforms as tfm
from pathlib import Path
from geometry.camera import CameraModel, DepthBackprojD
import torchvision.transforms as tfm
from torchvision.datasets.folder import pil_loader
from tools.trainers.endodepth import plEndoDepth
from tools.visualize import visual_depth, visual_rgb
from tools.o3d_visual import np6d_o3d_color, o3d
import json
from pytorch_dcsaunet import LKLmodel
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(
        description='Function to estimate depth maps of single or multiple images using an Endo-Depth model.')
parser.add_argument('--config', type=str, help='path to config json', required=True)

def preprocess_image(img):
    """
    对图像进行预处理，将其转换为PyTorch张量格式。

    Args:
        img (numpy.ndarray): 输入的图像，数据类型为 numpy 数组。

    Returns:
        torch.Tensor: 经过预处理后的图像，数据类型为 PyTorch 张量。
    """
    # 将图像转换为 float32 类型的 numpy 数组
    img = np.array(img).astype(np.float32)

    # 将通道维度放在第一个维度
    img = np.transpose(img, (2, 0, 1))

    # 将 numpy 数组转换为 PyTorch 张量
    img = torch.tensor(img)

    # 在第一个维度上添加一个批次维度
    img = img.unsqueeze(0)

    return img

def predict(args):
    # 加载模型和其他配置
    path = Path(args.log_path)
    ckpt = [f for f in (path / "checkpoints").glob("*.ckpt")]
    if len(ckpt) <= 0:
        raise RuntimeError("len(ckpt) <= 0")
    ckpt = str(ckpt[-1])
    hpam = path / "hparams.yaml"
    model = LKLmodel.MyPLModel.load_from_checkpoint(
        ckpt,
        test=True,
        hparams_file=str(hpam),
        map_location="cuda").cuda()

    # 加载相机和其他配置
    H, W = model.options.height, model.options.width
    cam = CameraModel(args.intrinsic_path)
    backproj = DepthBackprojD(H, W, cam.IK, cam.rd, cam.td)
    transform = tfm.Compose([
        tfm.ToTensor(),
        tfm.Resize((H, W)),
    ])

    # 处理输入图像
    images = Path(args.image_path)
    if images.is_dir():
        iter = tqdm(images.glob("*.png"))
    else:
        iter = tqdm([images])

    with torch.no_grad():
        for file in iter:
            colors = pil_loader(file)
            color = transform(colors)[None].cuda()
            colorl = preprocess_image(colors)
            color_np = colorl.squeeze(0).permute(1, 2, 0).cpu().numpy()
            colorl = transform(color_np)[None].cuda()

            # 运行模型获取深度图
            depth = model.forward(colorl)

            # 可视化
            pc = backproj.forward(depth).cuda()
            pc_col = torch.cat([pc[:, 0, :3], color], dim=1)
            pcd = np6d_o3d_color(pc_col.detach().cpu().view(6, -1).T.contiguous().numpy())

            if args.output_path is not None:
                outpath = Path(args.output_path).expanduser()
                if not outpath.exists():
                    import os
                    os.makedirs(outpath)

                f = file.stem
                src = visual_rgb(color, show=False)
                fname = '{}/{}.png'.format(outpath, f)
                cv2.imwrite(fname, src)
                img = visual_depth(depth, show=False)
                fname = '{}/{}.jpg'.format(outpath, f)
                cv2.imwrite(fname, img)
                fname = '{}/{}.npy'.format(outpath, f)
                np.save(fname, depth.cpu().numpy())
                fname = '{}/{}.ply'.format(outpath, f)
                o3d.io.write_point_cloud(fname, pcd, write_ascii=True)

            if args.show:
                o3d.visualization.draw_geometries([pcd], width=640, height=480)

if __name__ == "__main__":
    args = parser.parse_args()
    args_dict = vars(args)
    with open(args.config, 'r') as config_file:
        args_dict.update(json.load(config_file))
    predict(args)
