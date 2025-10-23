from gpu_pca import IncrementalPCAonGPU as IncrementalPCA
import numpy as np
from sklearn.mixture import GaussianMixture
import pickle
import argparse
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from utils import patch, ImageBboxSet
from vae import VanillaVAE, VQVAE

IMAGE_SIZE = (640, 640)
PATCH_SIZE = 64
PATCH_STRIDE = 64
PATCH_PADDING = 0

LATENT_DIM = 512


def main(args):
    # 加载模型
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
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=4)

    # 对训练集的隐变量进行PCA降维
    pca = IncrementalPCA(n_components=64)
    with torch.no_grad():
        for i, (images, meta) in tqdm(enumerate(dataloader), desc="PCA降维", total=len(dataloader)):
            if i > 5000:
                break
            images = patch(images, PATCH_SIZE, PATCH_STRIDE, PATCH_PADDING).to(args.device)
            mu = model(images)[2]
            pca.partial_fit(mu)
    pickle.dump(pca, open(args.pca_save_path, "wb"))

    # 对训练集的隐变量进行GMM拟合
    mus = []
    with torch.no_grad():
        for i, (images, meta) in tqdm(enumerate(dataloader), desc="GMM拟合", total=len(dataloader)):
            if i > 5000:
                break
            images = patch(images, PATCH_SIZE, PATCH_STRIDE, PATCH_PADDING).to(args.device)
            mu = model(images)[2]
            mus.append(pca.transform(mu).detach().cpu().numpy())
    mus = np.concatenate(mus, axis=0)

    gmm = GaussianMixture(n_components=args.n_components, covariance_type='full')
    gmm.fit(mus)
    pickle.dump(gmm, open(args.gmm_save_path, "wb"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GMM拟合训练集的隐变量分布")
    parser.add_argument("--model_path", type=str, default="vae.pt", help="加载模型的路径")
    parser.add_argument("--image_dir", type=str, default="images/train", help="加载数据集的目录")
    parser.add_argument("--pca_save_path", type=str, default="pca.pkl", help="保存PCA的路径")
    parser.add_argument("--gmm_save_path", type=str, default="gmm.pkl", help="保存GMM的路径")
    parser.add_argument("--n_components", type=int, default=20, help="GMM的成分数")
    parser.add_argument("--device", type=str, default="cuda", help="使用的设备")
    args = parser.parse_args()
    main(args)