import argparse
import os
import cv2
import numpy as np
from tqdm import tqdm
import pickle
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

from utils import ImageBboxSet, patch
from vae import VanillaVAE, VQVAE

IMAGE_SIZE = (640, 640)
LATENT_DIM = 512

PATCH_SIZE = 64
PATCH_STRIDE = 64
PATCH_PADDING = 0


def concat_patches(recon_image):
    """
    recon_image: [((H-K+2P)/S+1)*((W-K+2P)/S+1) x C x K x K]
    将recon_image当中各个patch重新拼接成一张大图，由于patch之间可能有重叠，所以对于重叠部分需要取平均值。
    返回recon_image_full: [1 x C x H x W]
    """
    # 获取原始图像尺寸
    original_h, original_w = IMAGE_SIZE  # (640, 640)
    C = recon_image.shape[1]  # 通道数
    K = PATCH_SIZE  # patch大小 (64)
    S = PATCH_STRIDE  # 步长 (64)
    P = PATCH_PADDING  # 填充 (0)
    
    # 计算patch网格大小
    num_patches_h = (original_h - K + 2 * P) // S + 1  # (640-64+0)//64+1 = 10
    num_patches_w = (original_w - K + 2 * P) // S + 1  # (640-64+0)//64+1 = 10
    
    # 初始化输出图像和计数矩阵
    recon_image_full = torch.zeros(1, C, original_h, original_w, device=recon_image.device)
    count_matrix = torch.zeros(original_h, original_w, device=recon_image.device)
    
    # 将每个patch放回原图位置
    patch_idx = 0
    for i in range(num_patches_h):
        for j in range(num_patches_w):
            # 计算当前patch在原图中的位置
            start_h = i * S
            end_h = start_h + K
            start_w = j * S
            end_w = start_w + K
            
            # 将patch添加到对应位置
            recon_image_full[0, :, start_h:end_h, start_w:end_w] += recon_image[patch_idx]
            count_matrix[start_h:end_h, start_w:end_w] += 1
            
            patch_idx += 1
    
    # 对重叠区域取平均值
    count_matrix = count_matrix.clamp(min=1)  # 避免除零
    recon_image_full = recon_image_full / count_matrix.unsqueeze(0).unsqueeze(0)
    
    return recon_image_full


def detect_anomaly(recon_image, image, threshold):
    """
    recon_image: [((H-K+2P)/S+1)*((W-K+2P)/S+1) x C x K x K]
    image: [((H-K+2P)/S+1)*((W-K+2P)/S+1) x C x K x K]
    计算recon_image和image之间的重构损失，如果重构损失大于threshold，则认为该区域为异常区域
    返回：
        anomaly: [((H-K+2P)/S+1)*((W-K+2P)/S+1)]
        recon_loss: [((H-K+2P)/S+1)*((W-K+2P)/S+1) x K x K]
        recon_loss_patch_level: [((H-K+2P)/S+1)*((W-K+2P)/S+1)]
    """
    recon_loss = F.mse_loss(recon_image, image, reduction='none').mean(1) # [((H-K+2P)/S+1)*((W-K+2P)/S+1) x K x K]
    recon_loss_patch_level = recon_loss.flatten(1).mean(1) # [((H-K+2P)/S+1)*((W-K+2P)/S+1)]
    anomaly = (recon_loss_patch_level > threshold).int()
    return anomaly, recon_loss, recon_loss_patch_level


def detect_anomaly_gmm(mu, gmm, pca, threshold):
    """
    mu: [((H-K+2P)/S+1)*((W-K+2P)/S+1) x D]
    gmm: GaussianMixture
    pca: IncrementalPCA
    计算mu在gmm中的对数似然，若小于阈值，则认为该区域为异常区域
    返回：
        anomaly: [((H-K+2P)/S+1)*((W-K+2P)/S+1)]
        anomaly_score: [((H-K+2P)/S+1)*((W-K+2P)/S+1)]
    """
    with torch.no_grad():
        log_likelihood = gmm.score_samples(pca.transform(mu).cpu().numpy())  # 对数似然
        anomaly_score = -log_likelihood  # 越大越异常
        anomaly = (anomaly_score > threshold).astype(np.int32)
        return torch.from_numpy(anomaly), torch.from_numpy(anomaly_score)


def detect_anomaly_kldv(mu, log_var, threshold):
    """
    mu: [((H-K+2P)/S+1)*((W-K+2P)/S+1) x D]
    log_var: [((H-K+2P)/S+1)*((W-K+2P)/S+1) x D]
    计算vae的隐变量分布与标准正态分布的KLDV，若大于阈值，则认为该区域为异常区域
    返回：
        anomaly: [((H-K+2P)/S+1)*((W-K+2P)/S+1)]
        anomaly_score: [((H-K+2P)/S+1)*((W-K+2P)/S+1)]
    """
    with torch.no_grad():
        # 计算KLD = 0.5 * sum(μ² + σ² - log(σ²) - 1)
        # 其中 σ² = exp(log_var)
        var = torch.exp(log_var)  # [N x D]
        
        # KLD = 0.5 * sum(μ² + σ² - log(σ²) - 1)
        # 简化：KLD = 0.5 * sum(μ² + σ² - log_var - 1)
        kld = 0.5 * torch.sum(mu.pow(2) + var - log_var - 1, dim=1)  # [N]
        
        # 异常分数就是KLD值
        anomaly_score = kld
        
        # 如果KLD大于阈值，则认为该区域为异常
        anomaly = (anomaly_score > threshold).int()
        
        return anomaly, anomaly_score


def show_anomaly(anomaly, recon_loss_patch_level, image, threshold):
    """
    anomaly: [((H-K+2P)/S+1)*((W-K+2P)/S+1)]
    recon_loss_patch_level: [((H-K+2P)/S+1)*((W-K+2P)/S+1)]
    image: [1 x C x H x W]
    threshold: float
    
    找出原图当中存在异常情况的patch，在原图相应位置上用冷暖色绘制异常损失值（异常损失低于阈值的像素不绘制）
    如果出现patch之间的重叠，则重叠部分取异常损失的平均值
    返回绘制了异常损失值的图像

    返回：
        image_with_anomaly: cv2.Image
    """
    # 获取原始图像尺寸
    original_h, original_w = IMAGE_SIZE  # (640, 640)
    K = PATCH_SIZE  # patch大小 (64)
    S = PATCH_STRIDE  # 步长 (64)
    P = PATCH_PADDING  # 填充 (0)
    
    # 计算patch网格大小
    num_patches_h = (original_h - K + 2 * P) // S + 1  # (640-64+0)//64+1 = 10
    num_patches_w = (original_w - K + 2 * P) // S + 1  # (640-64+0)//64+1 = 10
    
    # 初始化异常损失叠加图和计数矩阵
    anomaly_overlay = torch.zeros(original_h, original_w, device=recon_loss_patch_level.device)
    count_matrix = torch.zeros(original_h, original_w, device=recon_loss_patch_level.device)
    
    # 将每个异常patch的损失值叠加到原图对应位置
    patch_idx = 0
    for i in range(num_patches_h):
        for j in range(num_patches_w):
            # 只处理异常patch
            if anomaly[patch_idx] == 1:
                # 计算当前patch在原图中的位置
                start_h = i * S
                end_h = start_h + K
                start_w = j * S
                end_w = start_w + K
                
                # 将异常损失值添加到对应位置 (保持空间变化)
                anomaly_overlay[start_h:end_h, start_w:end_w] += recon_loss_patch_level[patch_idx]
                count_matrix[start_h:end_h, start_w:end_w] += 1
            
            patch_idx += 1
    
    # 对重叠区域取平均值
    count_matrix = count_matrix.clamp(min=1)  # 避免除零
    anomaly_overlay = anomaly_overlay / count_matrix
    
    # 将tensor转换为numpy数组
    image_np = image[0].cpu().permute(1, 2, 0).numpy()  # [H, W, C]
    anomaly_np = anomaly_overlay.cpu().numpy()  # [H, W]
    
    # 反归一化图像 (ImageNet标准化)
    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    image_np = image_np * std.numpy() + mean.numpy()
    image_np = np.clip(image_np, 0, 1)
    
    # 转换为uint8格式
    image_np = (image_np * 255).astype(np.uint8)
    
    # 创建异常热力图
    # 只显示超过阈值的区域
    mask = anomaly_np > threshold
    
    # 创建最终结果图像，初始化为原图
    result_image = image_np.copy().astype(np.float32)
    
    # 只对异常区域进行归一化
    anomaly_masked = np.where(mask, anomaly_np, 0)
    anomaly_normalized = anomaly_masked / anomaly_masked.max()
    
    # 创建热力图 (使用冷暖色：蓝色表示低损失，红色表示高损失)
    # 使用RdYlBu_r颜色映射 (红-黄-蓝，反向)
    colormap = plt.get_cmap('RdYlBu_r')
    heatmap = colormap(anomaly_normalized)
    
    # 只保留RGB通道，去掉alpha通道
    heatmap_rgb = heatmap[:, :, :3]
    
    # 将热力图转换为uint8
    heatmap_uint8 = (heatmap_rgb * 255).astype(np.uint8)
    
    # 只在异常区域进行半透明叠加
    alpha = 0.4  # 透明度参数
    for c in range(3):
        # 使用掩码确保只在异常区域应用热力图颜色
        result_image[:, :, c] = np.where(mask,
                                         alpha * heatmap_uint8[:, :, c] + (1 - alpha) * result_image[:, :, c],
                                         result_image[:, :, c])
    
    # 转换回uint8格式
    result_image = np.clip(result_image, 0, 255).astype(np.uint8)
    
    # 转换为BGR格式 (OpenCV格式)
    result_image_bgr = cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR)
    
    return result_image_bgr


def create_comparison_image(original_image, recon_image_full, anomaly_image):
    """
    创建并排显示三个图像的对比图
    
    参数:
        original_image: [1 x C x H x W] 原始图像tensor
        recon_image_full: [1 x C x H x W] 重构图像tensor  
        anomaly_image: cv2.Image 异常检测图像
    
    返回:
        combined_image: cv2.Image 并排拼接的图像
    """
    # 1. 处理原图像
    original_np = original_image[0].cpu().permute(1, 2, 0).numpy()  # [H, W, C]
    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    original_np = original_np * std.numpy() + mean.numpy()
    original_np = np.clip(original_np, 0, 1)
    original_np = (original_np * 255).astype(np.uint8)
    original_bgr = cv2.cvtColor(original_np, cv2.COLOR_RGB2BGR)
    
    # 2. 处理重构图像
    recon_np = recon_image_full[0].cpu().permute(1, 2, 0).numpy()  # [H, W, C]
    recon_np = recon_np * std.numpy() + mean.numpy()
    recon_np = np.clip(recon_np, 0, 1)
    recon_np = (recon_np * 255).astype(np.uint8)
    recon_bgr = cv2.cvtColor(recon_np, cv2.COLOR_RGB2BGR)
    
    # 3. 并排拼接三个图像
    combined_image = np.hstack([original_bgr, recon_bgr, anomaly_image])
    
    # 4. 添加标题文字
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    color = (255, 255, 255)  # 白色
    thickness = 2
    
    # 在图像上方添加标题
    cv2.putText(combined_image, "Original", (10, 30), font, font_scale, color, thickness)
    cv2.putText(combined_image, "Reconstructed", (original_bgr.shape[1] + 10, 30), font, font_scale, color, thickness)
    cv2.putText(combined_image, "Anomaly Detection", (original_bgr.shape[1] * 2 + 10, 30), font, font_scale, color, thickness)
    
    return combined_image


def main(args):
    # 加载模型
    # model = VQVAE(3, LATENT_DIM, num_embeddings=512)
    model = VanillaVAE(3, LATENT_DIM)
    model.load_state_dict(torch.load(args.model_path, weights_only=True)["model_state_dict"])
    model.eval()
    model.to(args.device)
    
    # 加载数据集
    dataset = ImageBboxSet(args.image_dir, transform=transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]))
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)

    # 加载GMM
    gmm = pickle.load(open(args.gmm_path, "rb"))
    pca = pickle.load(open(args.pca_path, "rb"))

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    with torch.no_grad():
        for batch_idx, (image, meta) in enumerate(tqdm(dataloader, desc="Processing images")):
            image = image.to(args.device) # [1 x C x H x W]
            image_name = meta["image_name"][0]

            patched_image = patch(image, PATCH_SIZE, PATCH_STRIDE, PATCH_PADDING) # [((H-K+2P)/S+1)*((W-K+2P)/S+1) x C x K x K]
            # recon_image, quantized_encoding, vq_loss = model(patched_image)
            recon_image, z, mu, log_var = model(patched_image)
            # recon_image: [((H-K+2P)/S+1)*((W-K+2P)/S+1) x C x K x K]
            recon_image_full = concat_patches(recon_image)
            # recon_image_full: [1 x C x H x W]
            
            # 检测异常
            # anomaly, recon_loss, recon_loss_patch_level = detect_anomaly(recon_image, patched_image, args.threshold)
            # anomaly, anomaly_score = detect_anomaly_gmm(mu, gmm, pca, args.threshold)
            anomaly, anomaly_score = detect_anomaly_kldv(mu, log_var, args.threshold)

            # 保存结果
            if torch.any(anomaly):
                output_path = os.path.join(args.output_dir, f"{image_name.split('.')[0]}_anomaly.jpg")
                # 显示异常区域
                # image_with_anomaly = show_anomaly(anomaly, recon_loss_patch_level, image, args.threshold)
                image_with_anomaly = show_anomaly(anomaly, anomaly_score, image, args.threshold)
                # 创建并排对比图像
                combined_image = create_comparison_image(image, recon_image_full, image_with_anomaly)
                cv2.imwrite(output_path, combined_image)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="推理VAE模型")
    parser.add_argument("--model_path", type=str, default="vae.pt", help="模型保存的路径")
    parser.add_argument("--gmm_path", type=str, default="gmm.pkl", help="GMM的路径")
    parser.add_argument("--pca_path", type=str, default="pca.pkl", help="PCA的路径")
    parser.add_argument("--image_dir", type=str, default="images/test", help="测试集目录")
    parser.add_argument("--output_dir", type=str, default="images/test_results", help="输出目录")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="设备")
    parser.add_argument("--threshold", type=float, default=0.5, help="重构损失阈值")
    args = parser.parse_args()
    main(args)