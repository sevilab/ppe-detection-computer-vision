from ultralytics import YOLO

def main():
    # Önceden eğitilmiş YOLOv8m (medium) modelini yüklüyoruz
    model = YOLO('yolov8m.pt')

    # Eğitimi başlatıyoruz
    print("Eğitim başlıyor...")
    results = model.train(
        data='data/data.yaml',
        epochs=50,
        imgsz=640,
        batch=8,            # RTX 2050 (4GB VRAM) için batch=16 yetmeyebilir (CUDA Out of Memory hatası almamak için 8'e düşürüldü)
        device=0,           # 0 numaralı GPU kullanılacak
        workers=4,          # Veri yükleme işlemi için 4 çekirdek
        
        # Veri Artırma (Data Augmentation) Parametreleri
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        scale=0.5,
        
        patience=10,        # 10 epoch boyunca iyileşme olmazsa eğitimi erken bitir
        project='results',
        name='yolov8m_ppe'
    )
    print("Eğitim tamamlandı! Sonuçlar 'results/yolov8m_ppe' klasörüne kaydedildi.")

if __name__ == '__main__':
    main()
