import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# 1. تحميل نموذج ResNet بدون الطبقة النهائية
# model = models.resnet50(pretrained=True)

state_dict = torch.load("models/resnet50-0676ba61.pth")
model = models.resnet50()
model.load_state_dict(state_dict)

model.eval()
model = torch.nn.Sequential(*list(model.children())[:-1])  # إزالة الطبقة الأخيرة

# 2. تجهيز صورة للتحويل إلى تمثيل رقمي
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# 3. استخراج الـ features من صورة
def extract_features(image_path):
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        features = model(image_tensor)
    return features.squeeze().numpy().flatten()

# 4. تحميل صور الداتابيز واستخراج الـ features لها
def load_database_features(database_folder):
    db_features = {}
    for filename in os.listdir(database_folder):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            path = os.path.join(database_folder, filename)
            db_features[filename] = extract_features(path)
    return db_features

# 5. إيجاد الصورة الأقرب
def find_most_similar(query_image, database_folder, similarity_threshold=0.85):
    query_feat = extract_features(query_image)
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

    if best_score >= similarity_threshold:
        return best_match, best_score
    else:
        return None, best_score

# 6. التجربة
query_image = "dandoni1.jpg"
database_folder = "assets"

match, score = find_most_similar(query_image, database_folder)

if match:
    print(f"\n✔️ Closest match: {match} (similarity: {score:.4f})")
else:
    print(f"\n❌ No strong match found. Best similarity: {score:.4f}")
