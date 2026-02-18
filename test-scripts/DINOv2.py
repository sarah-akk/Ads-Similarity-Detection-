import os
import torch
import numpy as np
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoImageProcessor, AutoModel
from sklearn.preprocessing import normalize

device = "cuda" if torch.cuda.is_available() else "cpu"

# تحميل DINOv2 محلياً
local_model_path = os.path.join(
    "models", "models--facebook--dinov2-base", "snapshots", "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
)
processor = AutoImageProcessor.from_pretrained(local_model_path)
model = AutoModel.from_pretrained(local_model_path).to(device)

model.eval()

# ✂️ دالة لقص وسط الصورة (لتقليل المشتتات)
def crop_center(image, percent=0.6):
    width, height = image.size
    new_width = int(width * percent)
    new_height = int(height * percent)
    left = (width - new_width) // 2
    top = (height - new_height) // 2
    return image.crop((left, top, left + new_width, top + new_height))

# 🔍 استخراج الميزات من صورة بعد قصها
def extract_features_dino(image_path):
    image = Image.open(image_path).convert("RGB")
    image = crop_center(image, percent=0.6)  # نُركز على الوسط

    inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    # استخدام تمثيل المتوسط بدلاً من [CLS]
    features = outputs.last_hidden_state.mean(dim=1).cpu().numpy().flatten()
    features = normalize(features.reshape(1, -1)).flatten()
    return features

# تحميل صور قاعدة البيانات واستخراج ميزاتها
def load_database_features(database_folder):
    db_features = {}
    for filename in os.listdir(database_folder):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            path = os.path.join(database_folder, filename)
            db_features[filename] = extract_features_dino(path)
    return db_features

# إيجاد أقرب صورة
def find_most_similar(query_image, database_folder, similarity_threshold=0.85):
    query_feat = extract_features_dino(query_image)
    db_feats = load_database_features(database_folder)

    best_match = None
    best_score = -1

    print("\n🔍 Cosine similarity scores:")
    for name, feat in db_feats.items():
        score = cosine_similarity([query_feat], [feat])[0][0]
        print(f"{name}: {score:.4f}")
        if score > best_score:
            best_score = score
            best_match = name

    return best_match, best_score

# تجربة
query_image = "test/marae3.jpg"
database_folder = "assets"

match, score = find_most_similar(query_image, database_folder, similarity_threshold=0.75)

if score >= 0.75:
    print(f"\n✔️ Closest match: {match} (similarity: {score:.4f})")
else:
    print(f"\n⚠️ Closest match (below threshold): {match} (similarity: {score:.4f})")
