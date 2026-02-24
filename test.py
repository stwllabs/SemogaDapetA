import torch
import functools

torch.load = functools.partial(torch.load, weights_only=False)

from ultralytics import YOLOv10

try:
    print("Sedang memuat model dengan jalur bypass...")
    model = YOLOv10("yolov10n.pt")
    print("✅ AKHIRNYA BERHASIL! Model YOLOv10 sudah siap.")
    
    print("Mencoba deteksi gambar contoh...")
    model.predict(source="https://ultralytics.com/images/bus.jpg", save=True)
    print("📸 Hasil tersimpan di runs/detect/predict")
    
except Exception as e:
    print(f"❌ Masih ada kendala: {e}")