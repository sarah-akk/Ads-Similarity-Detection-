from PIL import Image
import imagehash
import os

# حساب hash للصورة المدخلة
def get_hash(image_path):
    image = Image.open(image_path)
    return imagehash.phash(image)  # perceptual hash مناسب للتشويش والاختلافات البسيطة

# تحميل كل الصور في قاعدة البيانات مع الـ hash
def load_database_hashes(database_folder):
    db_hashes = {}
    print("📦 Database image hashes:")
    for filename in os.listdir(database_folder):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(database_folder, filename)
            hash_value = get_hash(img_path)
            db_hashes[filename] = hash_value
            print(f"  {filename}: {hash_value}")
    return db_hashes

# البحث عن أقرب صورة
def find_similar_image(query_image_path, database_folder, threshold=20):
    query_hash = get_hash(query_image_path)
    print(f"\n🔍 Query image hash:\n  {query_image_path}: {query_hash}\n")

    db_hashes = load_database_hashes(database_folder)

    # أقرب صورة
    closest_match = None
    closest_distance = float('inf')

    for name, db_hash in db_hashes.items():
        distance = query_hash - db_hash  # Hamming distance
        print(f"🧮 Distance to {name}: {distance}")
        if distance < closest_distance:
            closest_match = name
            closest_distance = distance

    # فلترة حسب عتبة التشابه
    if closest_distance <= threshold:
        return closest_match, closest_distance
    else:
        return None, closest_distance


# --- الاستدعاء ---

query_image = "afrah2.jpeg"
database_folder = "assets"

match, distance = find_similar_image(query_image, database_folder)

if match:
    print(f"\n✔️ Match found: {match} with distance {distance}")
else:
    print(f"\n❌ No similar image found. Closest distance: {distance}")
