# import torch
# print('CUDA版本:',torch.version.cuda)
# print('Pytorch版本:',torch.__version__)
# print('显卡是否可用:','可用' if(torch.cuda.is_available()) else '不可用')
# print('显卡数量:',torch.cuda.device_count())
# print('是否支持BF16数字格式:','支持' if (torch.cuda.is_bf16_supported()) else '不支持')
# print('当前显卡型号:',torch.cuda.get_device_name())
# print('当前显卡的CUDA算力:',torch.cuda.get_device_capability())
# print('当前显卡的总显存:',torch.cuda.get_device_properties(0).total_memory/1024/1024/1024,'GB')
# print('是否支持TensorCore:','支持' if (torch.cuda.get_device_properties(0).major >= 7) else '不支持')
# print('当前显卡的显存使用率:',torch.cuda.memory_allocated(0)/torch.cuda.get_device_properties(0).total_memory*100,'%')
#
#
# import torch
# flag = torch.cuda.is_available()
# print(flag)
#
# ngpu= 1
# # Decide which device we want to run on
# device = torch.device("cuda:0" if (torch.cuda.is_available() and ngpu > 0) else "cpu")
# print(device)
# print(torch.cuda.get_device_name(0))
# print(torch.rand(3,3).cuda())


#
#
# import numpy as np
# import matplotlib.pyplot as plt
# depthmap = np.load('data/blender-duodenum-5-211126/depth/00002392_depth.npy')    #使用numpy载入npy文件
# print(depthmap.shape)
# depth_squeezed = np.squeeze(depthmap)
# # 打印形状，确保已经被正确压缩
#
# plt.imshow(depth_squeezed)              #执行这一行后并不会立即看到图像，这一行更像是将depthmap载入到plt里
# plt.colorbar()                   #添加colorbar
# plt.savefig('lk/depthmap.jpg')       #执行后可以将文件保存为jpg格式图像，可以双击直接查看。也可以不执行这一行，直接执行下一行命令进行可视化。但是如果要使用命令行将其保存，则需要将这行代码置于下一行代码之前，不然保存的图像是空白的
# plt.show()                        #在线显示图像
#
# #若要将图像存为灰度图，可以执行如下两行代码
# import scipy.misc
# scipy.misc.imsave("depth.png", depthmap)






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
# from tools.trainers.endodepth import plEndoDepth
from tools.visualize import visual_depth, visual_rgb
from tools.o3d_visual import np6d_o3d_color, o3d
import json
from pytorch_dcsaunet import LKLmodel
import matplotlib.pyplot as plt
parser = argparse.ArgumentParser(
        description='Function to estimate depth maps of single or multiple images using an Endo-Depth model.')
parser.add_argument('--config', type=str, help='path to config json', required=True)

def predict(args):

    path = Path(args.log_path)
    ckpt = [f for f in (path / "checkpoints").glob("*.ckpt")]
    if len(ckpt) <= 0:
        raise RuntimeError("len(ckpt) <= 0")
    ckpt = str(ckpt[-1])
    hpam = path / "hparams.yaml"
    # Load model
    model = LKLmodel.MyPLModel.load_from_checkpoint(
        ckpt,
        test=True,
        hparams_file=str(hpam),
        map_location="cuda").cuda()

    # Load camera
    H, W = model.options.height, model.options.width
    cam = CameraModel(args.intrinsic_path)
    backproj = DepthBackprojD(H, W, cam.IK, cam.rd, cam.td)
    transform = tfm.Compose([
        tfm.ToTensor(),
        tfm.Resize((H, W)),
    ])

    images = Path(args.image_path)
    if images.is_dir():
        iter = tqdm(images.glob("*.png"))
    else:
        iter = tqdm([images])

    with torch.no_grad():
        for file in iter:
            # PREPROCESS
            color = pil_loader(file)
            color = transform(color)[None].to("cuda")
            depth = model.forward(color)


            # VISUALIZE
            pc = backproj.forward(depth).to("cuda")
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
