import os
import glob

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import Dataset


def get_files_recursive(dir, extensions):
    """获取目录下所有支持的文件, 递归搜索子目录"""
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(dir, '**', ext), recursive=True))
        files.extend(glob.glob(os.path.join(dir, '**', ext.upper()), recursive=True))
    return sorted(files)


def get_image_files(image_dir):
    """获取目录下所有支持的图像文件, 递归搜索子目录"""
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
    return get_files_recursive(image_dir, image_extensions)


def get_txt_label_files(label_dir):
    """获取目录下所有标签文件, 递归搜索子目录"""
    label_extensions = ['*.txt']
    return get_files_recursive(label_dir, label_extensions)


def get_json_label_files(label_dir):
    """获取目录下所有标签文件, 递归搜索子目录"""
    label_extensions = ['*.json']
    return get_files_recursive(label_dir, label_extensions)


class ImageBboxSet(Dataset):
    def __init__(self, image_dir, label_dir=None, transform=None, class_names=None):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.transform = transform
        self.class_names = class_names
        self.image_files = get_image_files(image_dir)
        self.label_files = get_txt_label_files(label_dir) if label_dir else None

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):
        image_file = self.image_files[index]
        label_file = self.label_files[index] if self.label_files else ""
        meta = {
            'image_path': image_file,
            'label_path': label_file,
            'image_name': os.path.basename(image_file),
            'label_name': os.path.basename(label_file) if label_file != "" else "",
        }

        image = Image.open(image_file)
        meta['image_size'] = image.size
        if self.transform:
            image = self.transform(image)

        if label_file != "":
            bboxes, classes = self.parse_label(label_file)
            return image, bboxes, classes, meta
        return image, meta
    
    def parse_label(self, label_file):
        with open(label_file, 'r') as f:
            label = f.readlines()
        label = [list(map(int, line.strip().split(',')[1:])) for line in label]
        classes = [line.strip().split(',')[0] for line in label]
        if self.class_names:
            classes = [self.class_names[i] for i in classes]
        return label, classes


def patch(input: Tensor, patch_size: int, patch_stride: int, patch_padding: int) -> Tensor:
    """
    对输入进行滑动窗口分块操作。
    输入：(Tensor) 输入张量 [N x C x H x W]
    输出：(Tensor) 分块后的张量 [N*((H-K+2P)/S+1)*((W-K+2P)/S+1) x C x K x K]
    
    参数：
    K: 分块大小
    S: 滑动步长
    P: 填充大小
    """
    # 使用unfold操作获取分块后的张量
    unfolded = F.unfold(input, kernel_size=patch_size, stride=patch_stride, padding=patch_padding)
    # unfolded形状: [N, C*K*K, L] 其中L = ((H-K+2P)/S+1)*((W-K+2P)/S+1)
    
    N, C_K_K, L = unfolded.shape
    C = input.shape[1]  # 通道数
    K = patch_size
    
    # 重塑为 [N*L, C, K, K]
    patches = unfolded.permute(0, 2, 1).contiguous()  # [N, L, C*K*K]
    patches = patches.view(N * L, C, K, K)  # [N*L, C, K, K]
    
    return patches


def tSNE(data: Tensor, n_components: int = 2) -> Tensor:
    """
    使用t-SNE将数据降维到n_components维
    
    Args:
        data: 数据，形状为 [n_samples, n_features]
        n_components: 降维后的维度

    Returns:
        Tensor: 降维后的数据，形状为 [n_samples, n_components]
    """
    # 将Tensor转换为numpy数组
    data_np = data.detach().cpu().numpy()
    
    # 创建t-SNE对象
    tsne = TSNE(n_components=n_components, random_state=42, perplexity=30, n_iter=1000)
    
    # 执行降维
    data_reduced = tsne.fit_transform(data_np)
    
    # 转换回Tensor
    return torch.tensor(data_reduced, dtype=data.dtype, device=data.device)


def plot_scatter(data: Tensor, labels: Tensor, title: str, save_path: str):
    """
    绘制散点图

    Args:
        data: 数据，形状为 [n_samples, n_features]
        labels: 标签，形状为 [n_samples]
        title: 标题
        save_path: 保存路径

    Returns:
        None
    
    注：标签为整数，表示不同的类别，每种类别分别使用不同的颜色绘制
    """
    # 将Tensor转换为numpy数组
    data_np = data.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    
    # 使用assert语句检查数据格式
    assert data_np.ndim == 2, f"数据必须是2维数组，当前维度: {data_np.ndim}"
    assert labels_np.ndim == 1, f"标签必须是1维数组，当前维度: {labels_np.ndim}"
    assert data_np.shape[0] == labels_np.shape[0], f"数据和标签的样本数量不匹配，数据: {data_np.shape[0]}, 标签: {labels_np.shape[0]}"
    assert data_np.shape[1] == 2, f"数据必须是2维特征用于散点图，当前特征维度: {data_np.shape[1]}"
    
    # 获取唯一的标签值
    unique_labels = np.unique(labels_np)
    n_classes = len(unique_labels)
    
    # 设置颜色映射
    colors = plt.cm.Set1(np.linspace(0, 1, n_classes))
    
    # 创建图形
    plt.figure(figsize=(10, 8))
    
    # 为每个类别绘制散点
    for i, label in enumerate(unique_labels):
        mask = labels_np == label
        plt.scatter(data_np[mask, 0], data_np[mask, 1], 
                   c=[colors[i]], label=f'Class {label}', 
                   alpha=0.7, s=50)
    
    # 设置图形属性
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Dimension 1', fontsize=12)
    plt.ylabel('Dimension 2', fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    
    # 确保保存目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # 保存图形
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()