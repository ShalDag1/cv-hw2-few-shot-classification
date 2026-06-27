"""
Run this script in the terminal to extract all features before opening the notebook.
Usage:
    source cv_venv/bin/activate
    python extract_features.py
"""
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoImageProcessor, AutoModel
from datasets import load_dataset, concatenate_datasets
import clip

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Always CPU for extraction (MPS can crash with some backbone ops in subprocess)
device = torch.device("cpu")
print("Device:", device)

FEATURES_DIR = Path("extracted_features")
FEATURES_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 32

DATASET_CONFIGS = {
    "stanford_cars": {"hf_id": "tanganke/stanford_cars"},
    "eurosat":       {"hf_id": "tanganke/eurosat"},
}

BACKBONE_CONFIGS = {
    "dinov2_small":  {"type": "hf",   "model_id": "facebook/dinov2-small"},
    "clip_rn50":     {"type": "clip", "model_id": "RN50"},
    "convnext_tiny": {"type": "hf",   "model_id": "facebook/convnext-tiny-224"},
}


def load_combined_dataset(dataset_name):
    ds = load_dataset(DATASET_CONFIGS[dataset_name]["hf_id"])
    splits = [ds[s] for s in ("train", "test") if s in ds]
    combined = concatenate_datasets(splits).shuffle(seed=SEED)
    return combined


def get_image_and_label(example):
    for col in ["image", "img", "jpg"]:
        if col in example:
            img = example[col]
            break
    for col in ["label", "labels", "cls", "class"]:
        if col in example:
            lbl = int(example[col])
            break
    if not isinstance(img, Image.Image):
        img = Image.open(img)
    return img.convert("RGB"), lbl


def load_backbone(backbone_name):
    cfg = BACKBONE_CONFIGS[backbone_name]
    if cfg["type"] == "hf":
        processor = AutoImageProcessor.from_pretrained(cfg["model_id"])
        model = AutoModel.from_pretrained(cfg["model_id"]).to(device).eval()
        for p in model.parameters():
            p.requires_grad = False
        return {"type": "hf", "processor": processor, "model": model}
    else:
        model, preprocess = clip.load(cfg["model_id"], device=device)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        return {"type": "clip", "preprocess": preprocess, "model": model}


@torch.no_grad()
def extract_hf_features(backbone, images):
    inputs = backbone["processor"](images=images, return_tensors="pt").to(device)
    out = backbone["model"](**inputs)
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        feat = out.pooler_output
    else:
        hs = out.last_hidden_state
        feat = hs[:, 0] if hs.ndim == 3 else hs.mean(dim=(2, 3))
    return F.normalize(feat, dim=1).cpu()


@torch.no_grad()
def extract_clip_features(backbone, images):
    tensors = torch.stack([backbone["preprocess"](i) for i in images]).to(device)
    feat = backbone["model"].encode_image(tensors).float()
    return F.normalize(feat, dim=1).cpu()


def extract_and_save(dataset_name, backbone_name):
    save_path = FEATURES_DIR / f"{dataset_name}_{backbone_name}_features.pt"
    if save_path.exists():
        print(f"Already exists, skipping: {save_path}")
        return
    dataset  = load_combined_dataset(dataset_name)
    backbone = load_backbone(backbone_name)
    all_features, all_labels = [], []
    for start in tqdm(range(0, len(dataset), BATCH_SIZE),
                      desc=f"{dataset_name} | {backbone_name}"):
        batch = dataset.select(range(start, min(start + BATCH_SIZE, len(dataset))))
        images, labels = zip(*[get_image_and_label(ex) for ex in batch])
        feat = (extract_hf_features(backbone, list(images))
                if backbone["type"] == "hf"
                else extract_clip_features(backbone, list(images)))
        all_features.append(feat)
        all_labels.extend(labels)
    features = torch.cat(all_features)
    labels   = torch.tensor(all_labels, dtype=torch.long)
    torch.save({"dataset_name": dataset_name, "backbone_name": backbone_name,
                "features": features, "labels": labels}, save_path)
    print(f"Saved {save_path}  {features.shape}")
    del backbone


if __name__ == "__main__":
    for ds in ["stanford_cars", "eurosat"]:
        for bb in ["dinov2_small", "clip_rn50", "convnext_tiny"]:
            extract_and_save(ds, bb)
    print("All features extracted.")
