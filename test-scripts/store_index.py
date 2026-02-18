# store_index.py

import os
import numpy as np
import faiss
import torch
import clip
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"
model_path = os.path.join("models", "ViT-B-32.pt")
model, preprocess = clip.load(model_path, device=device, jit=False)

def extract_features(image_path):
    image = preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        image_features = model.encode_image(image)
    return image_features.cpu().numpy().astype("float32").flatten()

def build_faiss_index(image_folder, index_path="index/faiss.index", id_map_path="index/id_map.txt"):
    os.makedirs("index", exist_ok=True)
    features = []
    ids = []

    for filename in os.listdir(image_folder):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            image_path = os.path.join(image_folder, filename)
            feature = extract_features(image_path)
            features.append(feature)
            ids.append(filename)

    features_np = np.vstack(features)
    dim = features_np.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(features_np)

    faiss.write_index(index, index_path)

    # Save image filenames in order
    with open(id_map_path, "w") as f:
        for img_id in ids:
            f.write(f"{img_id}\n")

    print(f"✅ Stored {len(ids)} image vectors to FAISS index.")

if __name__ == "__main__":
    build_faiss_index("source-adds")
