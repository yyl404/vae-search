import argparse
from tqdm import tqdm
import random
import os
from sklearn.mixture import GaussianMixture
from gpu_pca import IncrementalPCAonGPU as IncrementalPCA
import numpy as np
import pickle

import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR
from torchvision import transforms

from vae import VanillaVAE, VQVAE
from utils import ImageBboxSet, patch

IMAGE_SIZE = (640, 640)
LATENT_DIM = 512

PATCH_SIZE = 64
PATCH_STRIDE = 64
PATCH_PADDING = 0


def main(args):
    # 初始化模型
    # model = VQVAE(3, LATENT_DIM, num_embeddings=512)
    model = VanillaVAE(3, LATENT_DIM)

    # 初始化优化器
    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = MultiStepLR(optimizer, milestones=[int(0.6*args.epochs), int(0.8*args.epochs)], gamma=0.1)

    # 初始化损失函数
    criterion = model.loss_function
    
    # 加载数据集
    train_transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 为训练集和验证集创建独立的数据集实例
    train_dataset = ImageBboxSet(args.data_dir, transform=train_transform)
    val_dataset = ImageBboxSet(args.data_dir, transform=val_transform)

    # 创建训练集和验证集的索引
    indices = list(range(len(train_dataset)))
    random.shuffle(indices)
    train_indices, val_indices = indices[:int(len(indices) * 0.8)], indices[int(len(indices) * 0.8):]
    
    # 使用索引创建子集
    train_set = torch.utils.data.Subset(train_dataset, train_indices)
    val_set = torch.utils.data.Subset(val_dataset, val_indices)
    
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=4)

    if args.checkpoint:
        # 加载检查点
        checkpoint = torch.load(args.checkpoint)
        model.load_state_dict(checkpoint["model_state_dict"])
        start_epoch = checkpoint["epoch"]
        scheduler.step(start_epoch)
    else:
        start_epoch = 0

    # 创建日志目录
    os.makedirs(args.log_dir, exist_ok=True)

    # 开始训练
    model.train()
    model.to(args.device)
    best_loss = float('inf')
    for epoch in range(start_epoch, args.epochs):
        avg_train_loss = 0.0
        avg_val_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch[Train] {epoch+1}/{args.epochs} Loss: {avg_train_loss:.4f}")
        for i, (images, meta) in enumerate(pbar):
            # 对图像进行分块
            images = patch(images, PATCH_SIZE, PATCH_STRIDE, PATCH_PADDING).to(args.device)

            # recon_batch, quantized_encoding, vq_loss = model(images)
            recon_batch, z, mu, log_var = model(images)
            # loss = criterion(recon_batch, images, vq_loss)
            loss = criterion(recon_batch, images, mu, log_var, M_N=0.00025)
            
            optimizer.zero_grad()
            loss['loss'].backward()
            optimizer.step()

            avg_train_loss = avg_train_loss * (i / (i + 1)) + loss['loss'].item() / (i + 1)

            pbar.set_description(f"Epoch[Train] {epoch+1}/{args.epochs} Loss: {avg_train_loss:.4f} Lr: {scheduler.get_last_lr()[0]:.6f}")

        pbar = tqdm(val_loader, desc=f"Epoch[Val] {epoch+1}/{args.epochs} Loss: {avg_val_loss:.4f}")
        scheduler.step()

        for i, (images, meta) in enumerate(pbar):
            images = patch(images, PATCH_SIZE, PATCH_STRIDE, PATCH_PADDING).to(args.device)

            # recon_batch, quantized_encoding, vq_loss = model(images)
            recon_batch, z, mu, log_var = model(images)
            # loss = criterion(recon_batch, images, vq_loss)
            loss = criterion(recon_batch, images, mu, log_var, M_N=0.00025)
            
            avg_val_loss = avg_val_loss * (i / (i + 1)) + loss['Reconstruction_Loss'].item() / (i + 1)

            pbar.set_description(f"Epoch[Val] {epoch+1}/{args.epochs} Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
            }, f"{args.log_dir}/best.pt")

        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
        }, f"{args.log_dir}/last.pt")

    torch.save({
        "model_state_dict": model.state_dict()
    }, args.save_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练VAE模型")
    parser.add_argument("--data_dir", type=str, default="data/train_vae/normal", help="数据集目录")
    parser.add_argument("--checkpoint", type=str, default=None, help="训练检查点")
    parser.add_argument("--batch_size", type=int, default=8, help="批量大小")
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数")
    parser.add_argument("--lr", type=float, default=0.0001, help="学习率")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--save_path", type=str, default="vae.pt", help="模型保存的路径")
    parser.add_argument("--log_dir", type=str, default="logs", help="日志保存的路径")
    parser.add_argument("--device", type=str, default="cuda", help="设备")
    args = parser.parse_args()
    
    main(args)