## 单目内窥镜深度估计：A geometry-aware deep network

- **论文**: [A geometry-aware deep network for depth estimation in monocular endoscopy (EAAI 2023)](https://doi.org/10.1016/j.engappai.2023.105989)
- **原始项目**: [YYM-SIA/LINGMI-MR](https://github.com/YYM-SIA/LINGMI-MR)

![alt](files/structure.jpg)

本仓库包含训练与推理脚本（`train_depth.py` / `eval_depth.py`），并提供基于配置文件（`configs/*.json`）的一键运行方式。

---

## 安装与环境

### 依赖安装（推荐：先装 PyTorch，再装其余依赖）

1) 创建环境（任选其一）

**Conda**

```bash
conda env create -f environment.yml
conda activate lingmi-mr
```

**venv**

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
```

2) 安装 PyTorch / torchvision  
请按你的 CUDA/驱动环境使用 PyTorch 官方安装命令（最稳），参考：`https://pytorch.org/get-started/locally/`

3) 安装项目依赖

```bash
pip install -r requirements.txt
```

4)（可选）安装扩展依赖  
若你需要 EndoSLAM/位姿/李群相关功能（`pytorch3d`）或调试可视化工具：

```bash
pip install -r requirements-extra.txt
```

---

## 数据准备

### 1) 官方数据集/参考数据

- EndoSLAM: [CapsuleEndoscope/EndoSLAM](https://github.com/CapsuleEndoscope/EndoSLAM)
- ColonoscopyDepth: `http://cmic.cs.ucl.ac.uk/ColonoscopyDepth/`
- Scenario（合成场景）数据：README 原仓给出的下载链接见上游项目说明

![alt](files/dataset.jpg)

### 2) 本仓库默认的 Scenario/Blender 数据组织方式

`configs/blender_train.json` 默认指向 `data/blender`，训练时会读取：

- `data/blender/images/`：`0001.png`、`0002.png`...
- `data/blender/depth/`：`00000001_depth.npy`、`00000002_depth.npy`...

说明：仓库已默认 **不建议把 `data/` 提交到 GitHub**（见 `.gitignore`）。请在本地准备数据或提供下载脚本/链接。

---

## 训练

使用配置文件启动训练：

```bash
python train_depth.py --config configs/blender_train.json
```

训练日志默认写入当前目录（`lightning_logs/`），checkpoint 在：

- `lightning_logs/version_x/checkpoints/*.ckpt`

---

## 推理 / 评估（单张或文件夹）

1) 先修改 `configs/blender_eval.json`（最常改的是这些字段）：

- `log_path`: 指向训练输出的 `lightning_logs/version_x`
- `image_path`: 单张图片路径或图片文件夹（会遍历 `*.png`）
- `intrinsic_path`: 相机内参 yaml（如 `assets/blender.yaml`）
- `output_path`: 输出目录

2) 运行推理：

```bash
python eval_depth.py --config configs/blender_eval.json
```

输出内容（默认）：

- `output/*.png`：输入可视化
- `output/*.jpg`：深度可视化
- `output/*.npy`：深度数组
- `output/*.ply`：点云（需要 `open3d`）

---

## 配置文件说明（configs）

### `configs/blender_train.json`（训练）

常用字段：
- `data_path`: 训练数据根目录
- `log_dir`: 输出目录名（或用于你自定义管理）
- `num_epochs` / `batch_size` / `learning_rate`
- `height` / `width`：输入尺寸（需为 32 的倍数）
- `use_*_loss` 与 `weight_*`：损失项开关与权重

### `configs/blender_eval.json`（推理）

常用字段：
- `log_path` / `image_path` / `intrinsic_path` / `output_path`
- `show`: 是否弹窗显示点云（`open3d`）

---

## GitHub 发布建议

- 本仓库默认通过 `.gitignore` 忽略 `data/`、`*.ckpt`、`lightning_logs/` 等大文件与训练产物。
- 如果你确实需要上传模型权重，建议使用 Git LFS 或 GitHub Release（更合适）。

---

## Citation

如果对你有帮助，欢迎引用原论文：

```bibtex
@article{YANG2023105989,
title = {A geometry-aware deep network for depth estimation in monocular endoscopy},
author = {Yongming Yang and Shuwei Shao and Tao Yang and Peng Wang and Zhuo Yang and Chengdong Wu and Hao Liu},
journal = {Engineering Applications of Artificial Intelligence},
volume = {122},
pages = {105989},
year = {2023},
}
```

## 致谢

感谢相关工作与代码开源：AF-SfMLearner、BTS、EndoSLAM、Endo-Depth-and-Motion、Monodepth2 等（详见上游项目说明）。

## Demo

仓库内曾包含演示视频 `files/video.mp4`，但 **默认不建议直接提交大视频文件到 GitHub**（建议改用 Git LFS 或 GitHub Release）。