#
# import os
# from PIL import Image
# import shutil
# import numpy as np
#
# def extract_and_save_deep_images(folder_path, output_folder):
#     for filename in os.listdir(folder_path):
#         if filename.lower().endswith(".tiff"):
#             image_path = os.path.join(folder_path, filename)
#             img = Image.open(image_path)
#             # 处理图像，例如保存到新文件夹
#             new_image_path = os.path.join(output_folder, filename)
#             img.save(new_image_path)
#             img.close()
#
#
#
# def extract_and_save_png_images(folder_path, output_folder):
#     for filename in os.listdir(folder_path):
#         if filename.lower().endswith(".png"):
#             image_path = os.path.join(folder_path, filename)
#             img = Image.open(image_path)
#             # 处理图像，例如保存到新文件夹
#             new_image_path = os.path.join(output_folder, filename)
#             img.save(new_image_path)
#             img.close()
#
#
# # # 调用函数并传入文件夹路径和输出文件夹路径
# folder_path = "data/deepcolortest/img/T1"
# output_folder = "data/deepcolortest/process/prs"
# # 指定源文件夹和目标文件夹
# src_dir = "data/deepcolortest/process/prs"
# dst_dir = "data/deepcolortest/process/t1"
# deepoutfolder = "data/deepcolortest/gtdeep/prs"
# deepdstdir = "data/deepcolortest/gtdeep/t1"
# def process_deep(src_dir,dst_dir):
#     # 如果目标文件夹不存在，创建它
#     if not os.path.exists(dst_dir):
#         os.makedirs(dst_dir)
#
#     # 遍历源文件夹中的所有文件
#     for filename in os.listdir(src_dir):
#         # 如果文件名包含"deep"，则将其复制到目标文件夹
#         if "depth" in filename:
#             # shutil.move(os.path.join(src_dir, filename), dst_dir)
#             img = Image.open(os.path.join(src_dir, filename))
#             # img_array = np.array(img)
#             # # 缩小每个像素值1000倍
#             # img_array = img_array / 1000.0
#             # # 将数组转换回图像
#             # img = Image.fromarray(img_array)
#
#             new_img = img.resize((320, 320))
#             new_img.save(os.path.join(dst_dir, filename))
#
#
#
#
# def process_color(src_dir,dst_dir):
#     # 如果目标文件夹不存在，创建它
#     if not os.path.exists(dst_dir):
#         os.makedirs(dst_dir)
#
#     # 遍历源文件夹中的所有文件
#     for filename in os.listdir(src_dir):
#         # 如果文件名包含"color"，则将其复制到目标文件夹
#         if "color" in filename:
#             # shutil.move(os.path.join(src_dir, filename), dst_dir)
#             img = Image.open(os.path.join(src_dir, filename))
#             new_img = img.resize((320, 320))
#             new_img.save(os.path.join(dst_dir, filename))
import os
import shutil
from PIL import Image
def process_depth(src_root_dir, dst_dir):
    # 如果目标文件夹不存在，创建它
    if not os.path.exists(dst_dir):
        os.makedirs(dst_dir)

    # 遍历源根文件夹中的所有子文件夹
    for root, dirs, files in os.walk(src_root_dir):
        # print('root:',root,'dirs:',dirs,'files:',files)
        # 遍历当前子文件夹中的所有文件
        for filename in files:
            # 如果文件名以"Depth_"开头且以".png"结尾
            if filename.startswith("Depth_") and filename.endswith(".png"):
                # 构建新的文件名
                new_filename = "Depth_" + str(len(os.listdir(dst_dir)) + 1).zfill(4) + ".png"
                # 将文件复制到目标文件夹，并使用新文件名
                shutil.copyfile(os.path.join(root, filename), os.path.join(dst_dir, new_filename))

def process_color(src_root_dir, dst_dir):
    # 如果目标文件夹不存在，创建它
    if not os.path.exists(dst_dir):
        os.makedirs(dst_dir)

    # 遍历源根文件夹中的所有子文件夹
    for root, dirs, files in os.walk(src_root_dir):
        # print('root:',root,'dirs:',dirs,'files:',files)
        # 遍历当前子文件夹中的所有文件
        for filename in files:
            # 如果文件名以"Depth_"开头且以".png"结尾
            if filename.startswith("FrameBuffer_") and filename.endswith(".png"):
                # 构建新的文件名
                new_filename =  str(len(os.listdir(dst_dir)) + 1).zfill(4) + ".png"
                # 将文件复制到目标文件夹，并使用新文件名
                shutil.copyfile(os.path.join(root, filename), os.path.join(dst_dir, new_filename))
def process_size(src_dir, dst_dir):
    # 如果目标文件夹不存在，创建它
    if not os.path.exists(dst_dir):
        os.makedirs(dst_dir)

    # 遍历源文件夹中的所有文件
    for filename in os.listdir(src_dir):
        # 检查文件类型，只处理图像文件
        if filename.endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            try:
                # 打开图像文件
                img = Image.open(os.path.join(src_dir, filename))
                # 调整图像大小为 320x320
                new_img = img.resize((320, 320))
                # 将调整后的图像保存到目标文件夹中
                new_img.save(os.path.join(dst_dir, filename))
            except Exception as e:
                # 发生错误时输出错误信息
                print(f"Error processing file '{filename}': {e}")




def extract_and_rename_images(source_folder, destination_folder):
    # 确保目标文件夹存在，如果不存在则创建
    if not os.path.exists(destination_folder):
        os.makedirs(destination_folder)

    # 初始化计数器
    counter = 0

    # 遍历源文件夹中的每个子文件夹
    for folder_name in os.listdir(source_folder):
        folder_path = os.path.join(source_folder, folder_name)

        # 确保当前路径是一个文件夹而不是文件
        if os.path.isdir(folder_path):
            # 遍历文件夹中的每个文件
            for filename in os.listdir(folder_path):
                # 检查文件是否为图片文件（假设只处理 .png 格式的文件）
                if filename.endswith('.png'):
                    source_file_path = os.path.join(folder_path, filename)

                    # 指定新的文件名格式，并拼接出目标文件的完整路径
                    new_filename = f'{counter:05d}.png'
                    destination_file_path = os.path.join(destination_folder, new_filename)

                    # 移动文件并重命名
                    shutil.move(source_file_path, destination_file_path)
                    print(f'Moved and renamed: {source_file_path} -> {destination_file_path}')

                    # 更新计数器
                    counter += 1


def extract_and_rename_deep(source_folder, destination_folder):
    # 确保目标文件夹存在，如果不存在则创建
    if not os.path.exists(destination_folder):
        os.makedirs(destination_folder)

    # 初始化计数器
    counter = 0

    # 遍历源文件夹中的每个子文件夹
    for folder_name in os.listdir(source_folder):
        folder_path = os.path.join(source_folder, folder_name)

        # 确保当前路径是一个文件夹而不是文件
        if os.path.isdir(folder_path):
            # 遍历文件夹中的每个文件
            for filename in os.listdir(folder_path):
                # 检查文件是否为图片文件（假设只处理 .png 格式的文件）
                source_file_path = os.path.join(folder_path, filename)

                # 指定新的文件名格式，并拼接出目标文件的完整路径
                new_filename = f'{counter:08d}_depth.npy'  # 根据需要调整数字格式
                destination_file_path = os.path.join(destination_folder, new_filename)

                # 移动文件并重命名
                shutil.move(source_file_path, destination_file_path)
                print(f'Moved and renamed: {source_file_path} -> {destination_file_path}')

                # 更新计数器
                counter += 1
# 源文件夹路径
src_root_dir = "data/deepcolortest/gtdeep/T1DEEP"
# 目标文件夹路径
dst_dir = "data/deepcolortest/gtdeep/T1320"
# 调用函数处理深度图像
# process_depth(src_root_dir, dst_dir)
# process_color(src_root_dir, dst_dir)
# process_size(src_root_dir,dst_dir)
# extract_and_rename_images('data/LKLd/IMG','data/LKLd/ALLimg')

extract_and_rename_deep('data/LKLd/deepimg','data/LKLd/ALLdeep')

# extract_and_save_png_images(folder_path, output_folder)
# process_color(src_dir,dst_dir)
#
#
# extract_and_save_deep_images(folder_path, deepoutfolder)
# process_deep(deepoutfolder,deepdstdir)






# 调用函数进行图片提取和重命名
# extract_and_rename_images(source_folder, destination_folder)