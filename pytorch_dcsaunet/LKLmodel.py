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
import os
import cv2
import numpy as np

# Optional debug utilities (do not hard-require them for training/inference)
try:
    import torchviz  # type: ignore
except Exception:
    torchviz = None
try:
    from torchsummary import summary  # type: ignore
except Exception:
    summary = None


import matplotlib.pyplot as plt
import torchvision.utils as vutils


def save_images(images, save_dir,counter):
    os.makedirs(save_dir, exist_ok=True)

    for i, image in enumerate(images):
        print(image,'ccccccccccccsssssssssssssssssssssssssss')
        save_path = os.path.join(save_dir,  f'image_{counter:04d}.png')
        vutils.save_image(image, save_path)
        counter += 1


def show_images(images):
    batch_size = images.size(0)
    fig, axs = plt.subplots(1, batch_size, figsize=(15, 5))
    for i in range(batch_size):
        img = images[i].permute(1, 2, 0).cpu().numpy()
        print(img.shape)
        axs[i].imshow(img.astype(int))  # 将图像数据类型转换为整数
        axs[i].axis('off')
    plt.show()





class MyPLModel(pl.LightningModule):
    def __init__(self, options=None, test=None,frozen_stages=-1, *args, **kwargs):
        super(MyPLModel, self).__init__()

        istest = test is not None and test

        # process options from checkpoint
        if isinstance(options, dict):
            options = types.SimpleNamespace(**options)

        if not istest:
            # checking height and width are multiples of 32
            assert options.height % 32 == 0, "'height' must be a multiple of 32"
            assert options.width % 32 == 0, "'width' must be a multiple of 32"

            self.train_set, self.val_set = BlenderDataset(options.data_path), None

            dataset = self.train_set.src
            options.min_depth_units = dataset.log_near
            options.max_depth_units = dataset.log_far
            options.min_depth = dataset.near
            options.max_depth = dataset.far
            K, iK = dataset.get_intrinsic()

            # Optional debug image for epoch-end visualization
            test_path = os.path.join("data", "test.pth")
            if os.path.exists(test_path):
                test = torch.load(test_path, map_location="cpu")
                self.test = test.view(1, 3, *test.shape[-2:])
            else:
                self.test = None

            self.register_buffer("K", (K[:3, :3]).view(1, 3, 3))
            self.register_buffer("iK", (iK[:3, :3]).view(1, 3, 3))
            self.save_hyperparameters(options)

        else:
            self.register_buffer("K", torch.eye(3).view(1, 3, 3).float())
            self.register_buffer("iK", torch.eye(3).view(1, 3, 3).float())

        if options.backbone == 'transformer':
            window_size = int(options.encoder[-2:])

            if options.encoder[:-2] == 'base':
                embed_dim = 64
                depths = [2, 2, 18, 2]
                num_heads = [2, 4, 8, 16]
                in_channels = [64, 128, 256, 512]
            elif options.encoder[:-2] == 'large':
                embed_dim = 192
                depths = [2, 2, 18, 2]
                num_heads = [6, 12, 24, 48]
                in_channels = [192, 384, 768, 1536]
            elif options.encoder[:-2] == 'tiny':
                embed_dim = 96
                depths = [2, 2, 6, 2]
                num_heads = [3, 6, 12, 24]
                in_channels = [96, 192, 384, 768]

            backbone_cfg = dict(
                embed_dim=embed_dim,
                depths=depths,
                num_heads=num_heads,
                window_size=window_size,
                ape=False,
                drop_path_rate=0.3,
                patch_norm=True,
                use_checkpoint=False,
                frozen_stages=frozen_stages
            )
            self.encoder = SwinTransformer(**backbone_cfg)
            self.num_ch_enc = in_channels
        if options.backbone == 'resnet':
            self.encoder = ResnetAttentionEncoder(options.num_layers, False)
            self.num_ch_enc = self.encoder.num_ch_enc
            print('cllklkkcccccccccccbbbbbbbbbbrrrrrrrrrrrrrrnnnnnnnnnnnnnnnnnyyyyyyyyyyyyyyy')
        else:
            print("invalid backbone net!")

        if isinstance(options, dict):
            options = SimpleNamespace(**options)

        self.options = options
        # self.encoder = ResnetAttentionEncoder(self.options.num_layers, False)

        self.decoder = DepthDecoder(self.num_ch_enc, [0, 1, 2, 3])
        if istest:
            self.eval()

    def configure_optimizers(self):
        param = []
        param += list(self.encoder.parameters())
        param += list(self.decoder.parameters())
        opm = optim.Adam(param, self.options.learning_rate,
                         betas=self.options.betas,
                         weight_decay=self.options.weight_decay)
        lr = optim.lr_scheduler.ExponentialLR(
            opm, gamma=self.options.lr_decade_coeff, last_epoch=self.current_epoch - 1)
        return [opm], [lr]

    def forward(self, images: torch.Tensor):
        # features,featurescsa = self.encoder.forward(images)
        # outputs = self.decoder.forward(features,featurescsa, scales=self.options.scales)
        features = self.encoder.forward(images)
        outputs = self.decoder.forward(features, scales=self.options.scales)
        # if self.current_epoch == 0:
        #     save_images(images, save_dir='data/blender-duodenum-5-211126/imgs')
        return outputs

        # show_images(images,'input')
        #
        # # 显示输出结果
        # plt.subplot(1, 2, 2)
        # outputs_np = outputs[0].squeeze().cpu().detach().numpy()
        # plt.imshow(outputs_np, cmap='viridis')
        # plt.colorbar()
        # plt.title('Output Depth')
        # plt.axis('off')
        #
        # plt.show()

        # if self.current_epoch == 20:
        #     outputs_np = outputs[0].squeeze().cpu().detach().numpy()
        #     plt.imshow(outputs_np, cmap='viridis')
        #     plt.colorbar()
        #     plt.axis('off')
        #     plt.show()


        # outputss = outputs[0].cpu()
        #
        # # 将深度图像从张量转换为 NumPy 数组，并将通道维度调整到最后
        # depth_image = outputss.squeeze().detach().numpy()
        #
        # # 显示深度图像
        # plt.imshow(depth_image, cmap='gray')
        # plt.colorbar()  # 添加颜色条
        # plt.axis('off')  # 关闭坐标轴显示
        # plt.show()


        # if not self.training:
        #     _, depth = layers.disp_to_depth_log10(
        #         outputs, self.options.min_depth_units,
        #         self.options.max_depth_units, 1.0)
        #     return depth
        # else:
        #     return outputs


        if not self.training:
            _, depth = layers.disp_to_depth_log10(
                outputs, self.options.min_depth_units,
                self.options.max_depth_units, 1.0)

            return depth
        else:
            # if self.current_epoch == 20:
            #     depth = outputs[0].squeeze().cpu().detach().numpy()  # 将深度张量转换为 numpy 数组
            #     plt.imshow(depth, cmap='viridis')  # 显示深度图像，选择合适的颜色映射，例如 'viridis'
            #     plt.colorbar()  # 添加颜色条
            #     plt.axis('off')  # 关闭坐标轴显示
            #     plt.show()
            return outputs

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):

        self.train()
        I = torch.squeeze(batch["color"], 1)
        D = torch.squeeze(batch["depth"], 1)

        out = self.forward(I)

        _, D_ = layers.disp_to_depth_log10(
            out, self.options.min_depth_units,
            self.options.max_depth_units, 1.0)
        # print(I.shape,'IIIIIIIII',D.shape,'D',D_.shape,'DSDSDSDSDSDSSD')
        # show_images(I)


        losses = self.compute_loss(I, D, D_, prefix="train_")
        # print(I.shape,'sssssssssssssssssssssssss')
        # show_images(I)

        self.log_dict(losses, True)
        return losses["train_loss"]

    def on_train_epoch_end(self):
        sch = self.lr_schedulers()
        sch.step()
        self.log(f'lr', sch.get_last_lr()[0])

        # TEST
        if self.test is None:
            return
        self.eval()
        out = self.forward(self.test.to(self.device))
        _, depth = layers.disp_to_depth_log10(
            out, self.options.min_depth_units,
            self.options.max_depth_units, 1.0)
        depth = depth.detach().squeeze().cpu()
        depth = (depth / depth.max() * 255).to(torch.uint8)
        self.logger.experiment.add_image("depth", depth, self.current_epoch, dataformats="HW")

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):

        self.eval()
        I = torch.squeeze(batch["color"], 1)
        D = torch.squeeze(batch["depth"], 1)

        out = self.forward(I)
        # print('klklklklklklklkllllsssssssssssssssssssssss')
        show_images(I)
        _, D_ = layers.disp_to_depth_log10(
            out, self.options.min_depth_units,
            self.options.max_depth_units, 1.0)
        losses = self.compute_loss(I, D, D_, prefix="val_")
        self.log_dict(losses)

    def compute_loss(self, images: torch.Tensor, depth_gt: torch.Tensor, depth: torch.Tensor, prefix: str = ""):

        losses = {}
        # print(depth_gt.shape, 'gttttttttttttttttttt', depth, 'deppppppppppp')
        # show_images(images, title='Images')
        #
        # # 观察depth_gt图像
        # show_images(depth_gt, title='Ground Truth Depth')
        #
        # # 观察depth图像
        # show_images(depth, title='Predicted Depth')
        if self.options.use_smooth_loss:
            idepth = 1.0 / (depth + 1e-7)
            losssmooth = inverse_depth_smoothness_loss(idepth, images)
            losses[f'{prefix}loss/smooth'] = losssmooth
            # losses[f'{prefix}loss/smooth'] = inverse_depth_smoothness_loss(idepth, images)

        else:
            losses[f'{prefix}loss/smooth'] = 0.0

        if self.options.use_depth_loss:
            lossdeep = LOSSES.depth_loss(depth_gt, depth, use_depth=True, use_normal=False,
                                                              use_gradient=False)
            losses[f'{prefix}loss/depth'] = lossdeep
            # losses[f'{prefix}loss/depth'] = LOSSES.depth_loss(depth_gt, depth, use_depth=True, use_normal=True,
            #                                                   use_gradient=True)
        else:
            losses[f'{prefix}loss/depth'] = 0.0

        if self.options.use_normal_loss:
            lossnormalpc,lossnarmalnor = self.compute_normal_loss(depth, depth_gt,self.K)
            losses[f'{prefix}loss/pc'], losses[f'{prefix}loss/normal'] = lossnormalpc, lossnarmalnor
            # losses[f'{prefix}loss/pc'], losses[f'{prefix}loss/normal'] = self.compute_normal_loss(depth, depth_gt,
            #                                                                                       self.K)
        else:
            losses[f'{prefix}loss/pc'] = 0.0
            losses[f'{prefix}loss/normal'] = 0.0

        # losses[f'{prefix}loss'] = \
        #     self.options.weight_depth_loss * losses[f'{prefix}loss/depth'] + \
        #     self.options.weight_normal_pc_loss * losses[f'{prefix}loss/pc'] + \
        #     self.options.weight_normal_norm_loss * losses[f'{prefix}loss/normal'] + \
        #     self.options.weight_smooth_loss * losses[f'{prefix}loss/smooth']
        if self.options.use_edge_loss:
            losses[f'{prefix}loss/edge'] = self.edge_loss(depth, depth_gt)
        else:
            losses[f'{prefix}loss/edge'] = 0.0

        losses[f'{prefix}loss'] = \
            self.options.weight_depth_loss * losses[f'{prefix}loss/depth'] + \
            self.options.weight_normal_pc_loss * losses[f'{prefix}loss/pc'] + \
            self.options.weight_normal_norm_loss * losses[f'{prefix}loss/normal'] + \
            self.options.weight_smooth_loss * losses[f'{prefix}loss/smooth'] + \
            self.options.weight_edge_loss * losses[f'{prefix}loss/edge']


        # losses[f'{prefix}loss'] = self.options.weight_depth_loss * lossdeep + self.options.weight_normal_pc_loss * lossnormalpc+ self.options.weight_normal_norm_loss * lossnarmalnor+ self.options.weight_smooth_loss * losssmooth
        return losses

    def compute_normal_loss(self, depth: torch.Tensor, depth_gt: torch.Tensor, K0: torch.Tensor):
        B, C, H, W = depth_gt.shape

        K = K0.clone()
        K[..., 0, 0] *= W
        K[..., 1, 1] *= H
        K[..., 0, 2] *= (W - 1)
        K[..., 1, 2] *= (H - 1)

        pc0 = depth_to_3d(depth_gt, K)
        norm0 = depth_to_normals(depth_gt, K)
        pc1 = depth_to_3d(depth, K)
        norm1 = depth_to_normals(depth, K)

        loss_pc = F.l1_loss(pc0, pc1)
        simil_ = F.cosine_similarity(norm0, norm1, dim=-1)
        loss_normal = torch.mean(1.0 - simil_.abs())

        return loss_pc, loss_normal

    def edge_loss(self, preddeep, truedeep):
        # Apply Canny edge detection to both predicted and true depth maps
        edges_pred = torch.stack([self.canny_edge_detection(image.squeeze(0)) for image in preddeep])
        edges_true = torch.stack([self.canny_edge_detection(image.squeeze(0)) for image in truedeep])

        # Calculate loss
        loss = F.l1_loss(edges_pred, edges_true)

        return loss

    def canny_edge_detection(self, image):
        # Convert PyTorch tensor to numpy array and scale it to 0-255
        image_np = (image.detach().cpu().numpy() * 255).astype(np.uint8)

        # Equalize histogram
        image_eq = cv2.equalizeHist(image_np)

        # Calculate median of the equalized image
        median = np.median(image_eq)

        # Set lower and upper threshold
        lower = int(max(0, 0.6 * median))
        upper = int(min(255, 1.4 * median))

        # Apply Canny edge detection
        edges_np = cv2.Canny(image_eq, lower, upper)

        # Convert numpy array back to PyTorch tensor and scale it to 0-1
        edges = torch.from_numpy(edges_np).float().to(image.device) / 255

        return edges

#     def edge_loss(self, preddeep, truedeep):
#         # Sobel filter for edge detection
#         sobel_filter = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
#         sobel_filter = sobel_filter.view(1, 1, 3, 3).to(preddeep.device)
#
#         # Apply Sobel filter to both predicted and true depth maps
#         edges_pred = F.conv2d(preddeep, sobel_filter, padding=1)
#         edges_true = F.conv2d(truedeep, sobel_filter, padding=1)
#
#         # Calculate loss
#         loss = F.l1_loss(edges_pred, edges_true)
#
#         return loss
#
#
# def canny_edge_detection(image, low_threshold, high_threshold):
#     # Convert PyTorch tensor to numpy array
#     image_np = image.cpu().numpy()
#
#     # Apply Canny edge detection
#     edges_np = cv2.Canny(image_np, low_threshold, high_threshold)
#
#     # Convert numpy array back to PyTorch tensor
#     edges = torch.from_numpy(edges_np).to(image.device)
#
#     return edges







