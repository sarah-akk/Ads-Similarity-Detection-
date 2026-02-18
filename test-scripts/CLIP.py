# query_index.py
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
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

def load_id_map(id_map_path):
    with open(id_map_path, "r") as f:
        return [line.strip() for line in f.readlines()]

def query_faiss(query_image, index_path="index/faiss.index", id_map_path="index/id_map.txt", k=1):
    query_vector = extract_features(query_image).reshape(1, -1)

    index = faiss.read_index(index_path)
    id_map = load_id_map(id_map_path)

    D, I = index.search(query_vector, k)
    matched_index = I[0][0]
    similarity = 1 / (1 + D[0][0]) 

    return id_map[matched_index], similarity

if __name__ == "__main__":
    match, score = query_faiss("test-adds/dandoni2.jpg")
    print(f"\n✔️ Closest match: {match} (similarity proxy: {score:.4f})")
