import os
import random
import shutil

# Folder asal (Training)
train_img_path = "datasets/train/images"
train_lbl_path = "datasets/train/labels"

# Folder tujuan (Test)
test_img_path = "datasets/test/images"
test_lbl_path = "datasets/test/labels"

# Buat folder tujuan jika belum ada
os.makedirs(test_img_path, exist_ok=True)
os.makedirs(test_lbl_path, exist_ok=True)

# Ambil semua daftar file gambar
images = [f for f in os.listdir(train_img_path) if f.endswith(('.jpg', '.png', '.jpeg'))]

# Hitung 20% dari total gambar
jumlah_test = int(len(images) * 0.2)
foto_pilihan = random.sample(images, jumlah_test)

print(f"Memindahkan {len(foto_pilihan)} file ke folder test...")

for file_name in foto_pilihan:
    # Pindahkan Gambar
    shutil.move(os.path.join(train_img_path, file_name), os.path.join(test_img_path, file_name))
    
    # Pindahkan Label yang namanya sama (ganti .jpg jadi .txt)
    label_name = os.path.splitext(file_name)[0] + ".txt"
    label_asal = os.path.join(train_lbl_path, label_name)
    label_tujuan = os.path.join(test_lbl_path, label_name)
    
    if os.path.exists(label_asal):
        shutil.move(label_asal, label_tujuan)

print("✅ Selesai! Data sudah terbagi rapi.")