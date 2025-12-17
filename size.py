import os
from PIL import Image
import numpy as np
import cv2


#
# def resize_images_in_folder(folder_path):
#     for filename in os.listdir(folder_path):
#         if filename.endswith(".jpg") or filename.endswith(".png"):
#             img_path = os.path.join(folder_path, filename)
#             img = Image.open(img_path)
#             img_resized = img.resize((320, 320))
#             img_resized.save(img_path)
#             print(f"{filename} has been resized to 320x320.")
#
# # 请将下面的"your_folder_path"替换为你的文件夹路径
# resize_images_in_folder("data/T1/images")





# def rename_files_in_folder(folder_path):
#     i = 1
#     for filename in os.listdir(folder_path):
#         if filename.endswith(".png"):
#             new_filename = str(i).zfill(4) + ".png"
#             src = os.path.join(folder_path, filename)
#             dst = os.path.join(folder_path, new_filename)
#             os.rename(src, dst)
#             print(f"{filename} has been renamed to {new_filename}")
#             i += 1
#
# # 请将下面的"your_folder_path"替换为你的文件夹路径
# rename_files_in_folder("data/T1/depth")

#
# def convert_depth_png_to_npy(folder_path):
#     for filename in os.listdir(folder_path):
#         if filename.endswith(".png"):
#             img_path = os.path.join(folder_path, filename)
#             img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
#             npy_path = os.path.join(folder_path, filename.replace('.png', '.npy'))
#             np.save(npy_path, img)
#             print(f"{filename} has been converted to npy and saved as {npy_path}")
#
# # 请将下面的"your_folder_path"替换为你的文件夹路径
# convert_depth_png_to_npy("data/T1/depth")

# import torch
# import torch.nn.functional as F
# import math
#
# x = 1
# y = 2
#
# angle1 = math.atan2(y, x)
# angle2 = math.atan2(7,8)
# # # 将弧度转换为度
# # angle_in_degrees = math.degrees(angle1)
# ss=angle1-angle2
# result = math.cos(ss)  # 计算余弦值
# print(result)  # 输出余弦值
#
# A = torch.tensor([[1, 1], [3, 4], [5, 6]], dtype=torch.float32)
# B = torch.tensor([[7, 7], [9, 10], [11, 12]], dtype=torch.float32)
#
# cos_sim_dim0 = F.cosine_similarity(A, B, dim=0)
# cos_sim_dim1 = F.cosine_similarity(A, B, dim=1)
#
# print(cos_sim_dim0,'brolklkl',cos_sim_dim1,A[0])


import os
from PIL import Image
import shutil
import numpy as np

def extract_and_save_deep_images(folder_path, output_folder):
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".tiff"):
            image_path = os.path.join(folder_path, filename)
            img = Image.open(image_path)
            # 处理图像，例如保存到新文件夹
            new_image_path = os.path.join(output_folder, filename)
            img.save(new_image_path)
            img.close()



def extract_and_save_png_images(folder_path, output_folder):
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".png"):
            image_path = os.path.join(folder_path, filename)
            img = Image.open(image_path)
            # 处理图像，例如保存到新文件夹
            new_image_path = os.path.join(output_folder, filename)
            img.save(new_image_path)
            img.close()


# # 调用函数并传入文件夹路径和输出文件夹路径
folder_path = "data/deepcolortest/img/T1"
output_folder = "data/deepcolortest/process/prs"
# 指定源文件夹和目标文件夹
src_dir = "data/deepcolortest/process/prs"
dst_dir = "data/deepcolortest/process/t1"
deepoutfolder = "data/deepcolortest/gtdeep/prs"
deepdstdir = "data/deepcolortest/gtdeep/t1"
def process_deep(src_dir,dst_dir):
    # 如果目标文件夹不存在，创建它
    if not os.path.exists(dst_dir):
        os.makedirs(dst_dir)

    # 遍历源文件夹中的所有文件
    for filename in os.listdir(src_dir):
        # 如果文件名包含"deep"，则将其复制到目标文件夹
        if "depth" in filename:
            # shutil.move(os.path.join(src_dir, filename), dst_dir)
            img = Image.open(os.path.join(src_dir, filename))
            # img_array = np.array(img)
            # # 缩小每个像素值1000倍
            # img_array = img_array / 1000.0
            # # 将数组转换回图像
            # img = Image.fromarray(img_array)

            new_img = img.resize((320, 320))
            new_img.save(os.path.join(dst_dir, filename))




def process_color(src_dir,dst_dir):
    # 如果目标文件夹不存在，创建它
    if not os.path.exists(dst_dir):
        os.makedirs(dst_dir)

    # 遍历源文件夹中的所有文件
    for filename in os.listdir(src_dir):
        # 如果文件名包含"color"，则将其复制到目标文件夹
        if "color" in filename:
            # shutil.move(os.path.join(src_dir, filename), dst_dir)
            img = Image.open(os.path.join(src_dir, filename))
            new_img = img.resize((320, 320))
            new_img.save(os.path.join(dst_dir, filename))



# extract_and_save_png_images(folder_path, output_folder)
# process_color(src_dir,dst_dir)
#
#
# extract_and_save_deep_images(folder_path, deepoutfolder)
# process_deep(deepoutfolder,deepdstdir)




# data = np.load("data/blender-duodenum-5-211126/depth/00000007_depth.npy")
# img = Image.open("data/deepcolortest/gtdeep/sigmoiddepth/0490_depth.tiff")
#
# img_array = np.array(img)
#
# # 缩小每个像素值1000倍
# img_array = img_array / 1000.0
#
# # 将数组转换回图像
# img = Image.fromarray(img_array)
#
#
# max_value = np.max(data)
# average_value = np.mean(data)
#
# print("数组的最大值:", max_value)
# print("数组的平均值:", average_value)
# # # 获取图像的宽度和高度
# width, height = img.size
#
#
# print("图像宽度:", width)
# print("图像高度:", height)
# img_array = np.array(img)
#
# # 打印数组的形状和值
# print("数组形状:", img_array.shape)
# print("数组值:",img_array)
# print(img_array[120,61])
# print(data)
# num_zeros = np.count_nonzero(img_array == 0)
#
# print("值为 0 的元素数量:", num_zeros)
#
# average_value = np.mean(img_array)
#
# print("数组的平均值:", average_value)


# from PIL import Image
# import os
#
#
# def convert_tiff_folder_to_png_or_jpg(input_folder, output_folder, output_format='png'):
#     """
#     将输入文件夹中的所有TIFF文件转换为PNG或JPEG格式，并保存到指定的输出文件夹中。
#
#     参数：
#     - input_folder：包含TIFF文件的输入文件夹路径。
#     - output_folder：输出文件夹路径，转换后的图像将保存在这里。
#     - output_format：输出图像的格式，可以是'png'或'jpg'。默认为'png'。
#     """
#     # 确保输出文件夹存在
#     os.makedirs(output_folder, exist_ok=True)
#
#     # 循环处理每个TIFF文件
#     for filename in os.listdir(input_folder):
#         if filename.endswith(".tiff") or filename.endswith(".tif"):
#             # 构造输入和输出文件的完整路径
#             input_file = os.path.join(input_folder, filename)
#             if output_format == 'png':
#                 output_file = os.path.join(output_folder, os.path.splitext(filename)[0] + '.png')
#             elif output_format == 'jpg':
#                 output_file = os.path.join(output_folder, os.path.splitext(filename)[0] + '.jpg')
#             else:
#                 raise ValueError("Invalid output format. Supported formats are 'png' and 'jpg'.")
#
#             # 打开TIFF文件并转换格式，然后保存图像
#             img = Image.open(input_file)
#             img.save(output_file)
#             print(f"文件 {input_file} 已成功转换为 {output_format.upper()} 格式，并保存到 {output_file}。")
#
#
# # 示例用法
# input_folder = "data/deepcolortest/depth320"  # 包含TIFF文件的输入文件夹路径
# output_folder = "data/deepcolortest/dee"  # 输出文件夹路径
# output_format = 'png'  # 或者 'jpg'
# convert_tiff_folder_to_png_or_jpg(input_folder, output_folder, output_format)




# from PIL import Image
# import numpy as np
# import matplotlib.pyplot as plt
#
# # 打开 TIFF 文件
# depth_img = Image.open("0466_depth.tiff")
# img_array = np.array(depth_img)
#
# # 将数组转换为浮点数类型并缩小每个像素值1000倍
# img_array = img_array.astype(np.float32) / 1000.0
#
# # 将数组转换回图像
# new_img = Image.fromarray(img_array)
# # 将图像转换为 NumPy 数组
# depth_data = np.array(new_img)
# print(np.mean(depth_data))
#
# # 显示深度图像
# plt.imshow(depth_data, cmap='jet')  # 使用 'jet' 颜色映射
# plt.colorbar()  # 添加颜色条
# plt.title("Depth Image")  # 设置标题
# plt.axis('off')  # 关闭坐标轴
# plt.show()
#


# # 加载 .npy 文件
# depth_data = np.load("00000204_depth.npy")
#
# # 显示深度图
# plt.imshow(depth_data, cmap='jet')  # 使用 'jet' 颜色映射
# plt.colorbar()  # 添加颜色条
# plt.title("Depth Image")  # 设置标题
# plt.axis('off')  # 关闭坐标轴
# plt.show()


import cv2
import numpy as np

# 读取PNG文件
image_path = "data/blender/cc/Depth_5000.png"
img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)

# 检查图像是否成功读取
if img is None:
    print(f"Failed to read image: {image_path}")
else:
    print(f"Image shape: {img.shape}")

    # 将图像数据保存为npy文件
    np.save("data/blender/cc/00009010_depth.npy", img)
    print("00009001_depth.npy")
