import os
import math
import hashlib
import kagglehub
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import timm
from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.manifold import TSNE

import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


### Configuração
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR = "./resultados_cotb"
os.makedirs(os.path.join(OUTPUT_DIR, "gradcam_por_classe"), exist_ok=True)

BATCH_SIZE = 64
IMG_SIZE = 224
USE_AUGMENTATION = False
SEED = 42
NUM_WORKERS = 0 if os.name == "nt" else 4


### Dataset e Pré-processamento
class AnimalDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx], self.paths[idx]


def get_dataset_root():
    base_path = kagglehub.dataset_download("sanadalali/animal-categories-90-masters-of-survival")
    for root, dirs, _ in os.walk(base_path):
        if len(dirs) >= 90:
            return root
    return base_path


def get_file_hash(filepath):
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        hasher.update(f.read())
    return hasher.hexdigest()


def build_dataloaders(data_dir):
    classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    class_to_idx = {c: i for i, c in enumerate(classes)}

    paths, labels = [], []
    seen_hashes = set()
    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}

    for c in classes:
        cls_dir = os.path.join(data_dir, c)
        for fname in sorted(os.listdir(cls_dir)):
            if os.path.splitext(fname)[1].lower() not in valid_exts:
                continue
            full_path = os.path.join(cls_dir, fname)
            img_hash = get_file_hash(full_path)
            if img_hash not in seen_hashes:
                seen_hashes.add(img_hash)
                paths.append(full_path)
                labels.append(class_to_idx[c])

    X_train, X_test, y_train, y_test = train_test_split(
        paths, labels, test_size=0.20, stratify=labels, random_state=SEED
    )

    assert len(set(X_train).intersection(set(X_test))) == 0, "ERRO: Vazamento entre treino e teste!"

    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

    base_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ]) if USE_AUGMENTATION else base_transform

    train_loader = DataLoader(
        AnimalDataset(X_train, y_train, train_transform),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True
    )
    test_loader = DataLoader(
        AnimalDataset(X_test, y_test, base_transform),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True
    )

    return train_loader, test_loader, classes


### Extração
def load_backbone(name):
    if name == "resnet50":
        model = timm.create_model("resnet50.a1_in1k", pretrained=True, num_classes=0)
    elif name == "vit_small":
        model = timm.create_model("vit_small_patch16_224.augreg_in21k_ft_in1k", pretrained=True, num_classes=0)
    elif name == "dinov3":
        try:
            model = timm.create_model("vit_small_patch16_dinov3", pretrained=True, num_classes=0)
        except Exception:
            model = torch.hub.load("facebookresearch/dinov3", "dinov3_vits16")
    else:
        raise ValueError(f"Backbone desconhecido: {name}")

    return model.to(DEVICE).eval()


@torch.inference_mode()
def extract_embeddings(model, loader, desc="Extraindo"):
    embs_list, labels_list, paths_list = [], [], []

    for imgs, labels, paths in tqdm(loader, desc=desc):
        imgs = imgs.to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            feats = model(imgs)
            feats = F.normalize(feats.float(), p=2, dim=1)

        embs_list.append(feats.cpu().numpy())
        labels_list.append(labels.numpy())
        paths_list.extend(paths)

    return np.vstack(embs_list), np.concatenate(labels_list), paths_list


### Classificação
def train_and_eval_svm(X_train, y_train, X_test, y_test, model_name):
    svm = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=SEED)
    svm.fit(X_train, y_train)

    y_pred = svm.predict(X_test)
    y_prob = svm.predict_proba(X_test)

    top1 = accuracy_score(y_test, y_pred)
    top5 = top_k_accuracy_score(y_test, y_prob, k=5)
    f1 = f1_score(y_test, y_pred, average="macro")

    print(f"[{model_name}] Top-1 Acc: {top1:.4f} | Top-5 Acc: {top5:.4f} | Macro-F1: {f1:.4f}")
    return svm, y_pred, y_prob


### Explicabilidade (t-SNE e Grad-CAM Comparativo)
def generate_tsne(embeddings, labels, title, filename):
    print(f"Gerando t-SNE: {title}...")
    tsne = TSNE(n_components=2, perplexity=30, metric="cosine", init="pca", random_state=SEED)
    proj = tsne.fit_transform(embeddings)

    plt.figure(figsize=(14, 10), dpi=300)
    scatter = plt.scatter(proj[:, 0], proj[:, 1], c=labels, cmap="tab20", s=25, alpha=0.8)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel("Dimensão 1")
    plt.ylabel("Dimensão 2")
    plt.colorbar(scatter, label="Índice da Classe (0-89)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename))
    plt.close()


def reshape_transform_vit(tensor):
    num_tokens = tensor.shape[1]
    grid_size = int(math.sqrt(num_tokens - 1))
    spatial_tokens = tensor[:, -grid_size * grid_size:, :]
    result = spatial_tokens.reshape(tensor.size(0), grid_size, grid_size, tensor.size(2))
    return result.transpose(2, 3).transpose(1, 2)


class BackboneWithLinearHead(torch.nn.Module):
    def __init__(self, backbone, svm_model):
        super().__init__()
        self.backbone = backbone
        self.head = torch.nn.Linear(svm_model.support_vectors_.shape[1], len(svm_model.classes_), bias=False)
        weights = []
        start = 0
        for count in svm_model.n_support_:
            sv_class = svm_model.support_vectors_[start:start + count].mean(axis=0)
            weights.append(sv_class)
            start += count
        self.head.weight.data = torch.tensor(np.array(weights), dtype=torch.float32)

    def forward(self, x):
        feats = F.normalize(self.backbone(x), p=2, dim=1)
        return self.head(feats)


def generate_gradcam_comparison_all(models_dict, svms_dict, test_paths, test_labels, classes):
    print("Gerando Grad-CAM comparativo (Original | ResNet50 | ViT-Small | DINOv3) - 1 por classe...")
    arch_order = ["resnet50", "vit_small", "dinov3"]
    cams = {}

    for arch in arch_order:
        wrapped = BackboneWithLinearHead(models_dict[arch], svms_dict[arch]).to(DEVICE).eval()
        if arch == "resnet50":
            target_layers = [wrapped.backbone.layer4[-1]]
            reshape_fn = None
        else:
            target_layers = [wrapped.backbone.blocks[-1].norm1]
            reshape_fn = reshape_transform_vit

        cams[arch] = GradCAM(model=wrapped, target_layers=target_layers, reshape_transform=reshape_fn)

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    seen_classes = set()
    for path, label in tqdm(zip(test_paths, test_labels), total=len(test_labels)):
        if label in seen_classes:
            continue
        seen_classes.add(label)

        raw_img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        rgb_float = np.float32(raw_img) / 255.0
        input_tensor = transform(raw_img).unsqueeze(0).to(DEVICE)
        targets = [ClassifierOutputTarget(int(label))]

        fig, axes = plt.subplots(1, 4, figsize=(14, 3.5), dpi=200)
        axes[0].imshow(raw_img)
        axes[0].set_title(f"Original: {classes[label]}", fontsize=10, fontweight="bold")
        axes[0].axis("off")

        for idx, arch in enumerate(arch_order, start=1):
            grayscale_cam = cams[arch](input_tensor=input_tensor, targets=targets)[0, :]
            vis = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)
            axes[idx].imshow(vis)
            axes[idx].set_title(f"Grad-CAM ({arch})", fontsize=10)
            axes[idx].axis("off")

        plt.tight_layout()
        save_name = f"{label:02d}_{classes[label]}_comparativo.png"
        plt.savefig(os.path.join(OUTPUT_DIR, "gradcam_por_classe", save_name))
        plt.close()

        if len(seen_classes) == len(classes):
            break


### Execução Principal
if __name__ == "__main__":
    print(f"Executando em: {DEVICE}")
    data_dir = get_dataset_root()
    train_loader, test_loader, classes = build_dataloaders(data_dir)
    print(f"Total de classes: {len(classes)} | Treino: {len(train_loader.dataset)} | Teste: {len(test_loader.dataset)}")

    backbones = ["resnet50", "vit_small", "dinov3"]
    train_embeddings, test_embeddings = {}, {}
    loaded_models, trained_svms = {}, {}

    for b_name in backbones:
        model = load_backbone(b_name)
        loaded_models[b_name] = model

        X_tr, y_tr, _ = extract_embeddings(model, train_loader, desc=f"Treino [{b_name}]")
        X_te, y_te, test_paths = extract_embeddings(model, test_loader, desc=f"Teste [{b_name}]")

        train_embeddings[b_name] = X_tr
        test_embeddings[b_name] = X_te

        svm_clf, _, _ = train_and_eval_svm(X_tr, y_tr, X_te, y_te, model_name=f"SVM + {b_name}")
        trained_svms[b_name] = svm_clf

    # Fusão por Concatenação
    X_tr_concat = np.hstack([train_embeddings[b] for b in backbones])
    X_te_concat = np.hstack([test_embeddings[b] for b in backbones])
    train_and_eval_svm(X_tr_concat, y_tr, X_te_concat, y_te, model_name="SVM + Fusão Concatenada")

    # t-SNE e Grad-CAM Comparativo (90 figuras com 4 painéis)
    generate_tsne(test_embeddings["dinov3"], y_te, "t-SNE - Embeddings DINOv3", "tsne_dinov3.png")
    generate_tsne(X_te_concat, y_te, "t-SNE - Fusão Concatenada", "tsne_fusao.png")
    generate_gradcam_comparison_all(loaded_models, trained_svms, test_paths, y_te, classes)