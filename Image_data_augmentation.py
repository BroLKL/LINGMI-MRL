import torch
import torchvision
from torch import nn
from d2l import torch as d2l
import os
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import albumentations as A
import os
from torchvision import transforms
import matplotlib.pyplot as plt
import random
import shutil
import cv2
class RandomAugmentation:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img, deep):
        if random.random() < self.p:
            img, deep = self.random_horizontal_flip(img, deep)
            img, deep = self.random_vertical_flip(img, deep)
            img, deep = self.random_resized_crop(img, deep)
        return img, deep

    def random_horizontal_flip(self, img, deep):
        if random.random() < self.p:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            if isinstance(deep, np.ndarray):
                deep = np.fliplr(deep)
            else:
                deep = deep.transpose(Image.FLIP_LEFT_RIGHT)
        return img, deep

    def random_vertical_flip(self, img, deep):
        if random.random() < self.p:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
            if isinstance(deep, np.ndarray):
                deep = np.flipud(deep)
            else:
                deep = deep.transpose(Image.FLIP_TOP_BOTTOM)
        return img, deep

    # def random_resized_crop(self, img, deep):
    #     if random.random() < self.p:
    #         width, height = img.size
    #         target_area = random.uniform(0.1, 1) * width * height
    #         aspect_ratio = random.uniform(0.5, 2)
    #         w = int(round((target_area * aspect_ratio) ** 0.5))
    #         h = int(round((target_area / aspect_ratio) ** 0.5))
    #         sigw = min(width, w)
    #         sigh = min(height, h)
    #         balw = width - sigw
    #         balh = height - sigh
    #         i = random.randint(0, balw)
    #         j = random.randint(0, balh)
    #         img_cropped = img.crop((i, j , i + sigw, j+sigh))
    #         if isinstance(deep, np.ndarray):
    #             i_deep = i
    #             j_deep = j
    #             deep_cropped = deep[j_deep:j_deep + sigh, i_deep:i_deep + sigw]
    #         else:
    #             deep_cropped = deep.crop((i, j , i + sigw, j+sigh))
    #         return img_cropped, deep_cropped
    #     else:
    #         return img, deep
    def random_resized_crop(self, img, deep):
        if random.random() < self.p:
            width, height = img.size
            target_area = random.uniform(0.1, 1) * width * height
            aspect_ratio = random.uniform(0.5, 2)
            w = int(round((target_area * aspect_ratio) ** 0.5))
            h = int(round((target_area / aspect_ratio) ** 0.5))
            sigw = min(width, w)
            sigh = min(height, h)
            balw = width - sigw
            balh = height - sigh
            i = random.randint(0, balw)
            j = random.randint(0, balh)

            # 裁剪图像
            img_cropped = img.crop((i, j, i + sigw, j + sigh))
            # 调整裁剪后的图像大小为 (320, 320)
            img_cropped = img_cropped.resize((320, 320), Image.BILINEAR)

            if isinstance(deep, np.ndarray):
                i_deep = i
                j_deep = j
                # 裁剪深度数据
                deep_cropped = deep[j_deep:j_deep + sigh, i_deep:i_deep + sigw]
                # 调整裁剪后的深度数据大小为 (320, 320)
                deep_cropped = np.array(Image.fromarray(deep_cropped).resize((320, 320), Image.BILINEAR))
            else:
                # 裁剪深度图像
                deep_cropped = deep.crop((i, j, i + sigw, j + sigh))
                # 调整裁剪后的深度图像大小为 (320, 320)
                deep_cropped = deep_cropped.resize((320, 320), Image.BILINEAR)

            return img_cropped, deep_cropped
        else:
            return img, deep




# depth_data = np.load('00000450_depth.npy')
# depth = np.flipud(depth_data)
#
# # d2l.plt.imshow(depth_data)
# d2l.plt.imshow(depth)
# plt.show()





# torch.manual_seed(42)





def apply(img, aug, num_rows=2, num_cols=4, scale=1.5):
    Y = [aug(img) for _ in range(num_rows * num_cols)]
    d2l.show_images(Y, num_rows, num_cols, scale=scale)
    plt.show()



img = d2l.Image.open('cw.png')
# depth_data = np.load('00000204_depth.npy')
depth_data = d2l.Image.open('4211.png')
# d2l.plt.imshow(depth_data)
# plt.show()

# augmented_image = augmentation(img)
# apply(img, augmentation)
# apply(depth_data,augmentation)

augmentation = RandomAugmentation(p=0.5)
def process_images_and_depths(image_folder, depth_folder, output_folderimg, output_folderdeep, num_images):
    # 确保输出文件夹存在
    os.makedirs(output_folderimg, exist_ok=True)
    os.makedirs(output_folderdeep, exist_ok=True)

    # 加载图像和深度图像文件名并排序
    image_filenames = sorted(os.listdir(image_folder))
    depth_filenames = sorted(os.listdir(depth_folder))

    # 确保图像文件和深度文件数量一致
    assert len(image_filenames) == len(depth_filenames)

    for i in range(num_images):
        # 读取图像和深度图像
        image_filename = os.path.join(image_folder, image_filenames[i])
        depth_filename = os.path.join(depth_folder, depth_filenames[i])
        image = Image.open(image_filename)
        depth = np.load(depth_filename)

        # 应用数据增强
        augmented_image, augmented_depth = augmentation(image, depth)

        # 存储增强后的图像和深度图像
        output_image_filename = os.path.join(output_folderimg, f"{i:04d}.png")
        output_depth_filename = os.path.join(output_folderdeep, f"{i:08d}_depth.npy")
        augmented_image.save(output_image_filename)
        np.save(output_depth_filename, augmented_depth)

# 使用示例
# process_images_and_depths("data/blender/imageo", "data/blender/deptho", "data/blender/augmented_data", "data/blender/augmented_depths", num_images=4500)



#
# depth_data = np.load('data/blender/augmented_depths/00000109_depth.npy')
# print(depth_data.shape)
# # 可视化深度图
# plt.imshow(depth_data, cmap='gray')
# plt.colorbar()
# plt.show()



def rename_images(input_folders, output_folder, num_images):
    # 确保输出文件夹存在
    os.makedirs(output_folder, exist_ok=True)

    count = 0  # 计数器用于跟踪已处理的图像数量

    # 逐个处理输入文件夹
    for folder in input_folders:
        # 列出文件夹中的所有文件
        files = sorted(os.listdir(folder))

        # 确保处理的文件数量不超过指定数量
        for i in range(min(num_images, len(files))):
            # 读取图像文件
            filename = os.path.join(folder, files[i])
            img = Image.open(filename)

            # 构造新的文件名
            new_filename = os.path.join(output_folder, f"{count:04d}.png")

            # 保存图像文件
            img.save(new_filename)

            count += 1  # 更新计数器




def extract_and_rename_npys(input_folders, output_folder):
    # 确保输出文件夹存在
    os.makedirs(output_folder, exist_ok=True)

    # 初始化计数器
    npy_count = 0

    # 遍历输入文件夹
    for folder in input_folders:
        # 遍历文件夹中的.npy文件
        for filename in sorted(os.listdir(folder)):
            if filename.endswith(".npy"):
                # 读取.npy文件
                npy_path = os.path.join(folder, filename)
                npy_data = np.load(npy_path)

                # 生成新的文件名
                new_filename = f"{npy_count:08d}_depth.npy"
                new_npy_path = os.path.join(output_folder, new_filename)

                # 保存.npy文件
                np.save(new_npy_path, npy_data)

                # 更新计数器
                npy_count += 1



# # 指定输入文件夹和输出文件夹路径
# input_folders = ["data/asd/imageo", "data/asd/augmented_data"]
# output_folder = "data/asd/images"
# num_images_per_folder = 4500  # 每个文件夹中的图像数量
#
# # 执行重命名操作
# rename_images(input_folders, output_folder, num_images_per_folder * 2)  # 总图像数量为每个文件夹中的图像数量的两倍
#
#
# input_folders = ["data/bsd/deptho", "data/bsd/augmented_depths"]  # 替换为实际的文件夹路径
#
# # 输出文件夹
# output_folder = "data/bsd/depth"  # 替换为实际的输出文件夹路径
#
# # 提取并重命名.npy文件
# extract_and_rename_npys(input_folders, output_folder)