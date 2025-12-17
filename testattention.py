import torch
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
from pytorch_dcsaunet.lklattention import nchwAttentionLePE
# 加载图片并转换为tensor
img_path = "lk/depthmap.jpg"
img = Image.open(img_path)
transform = transforms.Compose([transforms.Resize((224, 224)),
                                transforms.ToTensor()])
img_tensor = transform(img).unsqueeze(0)  # 添加 batch 维度

# 创建注意力网络模型
attention_model = nchwAttentionLePE(dim=8)

# 使用注意力网络处理图片
output_img = attention_model(img_tensor)

# 将输出的张量转换回 PIL 图像
output_img = transforms.ToPILImage()(output_img.squeeze(0))

# 显示原始图片和处理后的图片
fig, axs = plt.subplots(1, 2, figsize=(10, 5))
axs[0].imshow(img)
axs[0].set_title('Original Image')
axs[0].axis('off')
axs[1].imshow(output_img)
axs[1].set_title('Output Image after Attention')
axs[1].axis('off')
plt.show()
