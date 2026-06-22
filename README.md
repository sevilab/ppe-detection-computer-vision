# ppe-detection-computer-vision
An AI-powered PPE (Personal Protective Equipment) detection and safety compliance system that compares YOLOv8 and Faster R-CNN models, featuring a smart partial-body detection logic and an interactive Streamlit UI

# 👷‍♂️ Akıllı İSG Denetim Sistemi (PPE Detection)

![YOLOv8](https://img.shields.io/badge/YOLOv8-medium-blue)
![Faster R-CNN](https://img.shields.io/badge/Faster_R--CNN-ResNet50-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-red)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C)

Bu proje, şantiye ve fabrika gibi yüksek riskli endüstriyel ortamlarda çalışanların **Kişisel Koruyucu Donanım (KKD)** kurallarına uyup uymadığını otomatik olarak denetleyen bilgisayarlı görü tabanlı bir yapay zeka sistemidir.

Proje kapsamında **YOLOv8m** ve **Faster R-CNN** modelleri aynı veri seti üzerinde eğitilerek karşılaştırılmış ve tespit edilen ekipmanları doğru personelle eşleştiren özel bir **Akıllı İSG Karar Algoritması** geliştirilmiştir.

---

## ✨ Öne Çıkan Özellikler

*   **Çift Model Karşılaştırması:** YOLOv8m (tek aşamalı, hızlı) ve Faster R-CNN (iki aşamalı, detaycı) modellerinin uçtan uca entegrasyonu.
*   **Akıllı Eşleştirme Algoritması:** Geleneksel nesne tespitinin ötesinde, IoU (Kesişim Alanı) mantığı kullanarak hangi baretin/yeleğin hangi çalışana ait olduğunu bulma yeteneği.
*   **Yarım Beden (Half-Body) Tespiti:** Belden yukarısı görünen çalışanlar için otomatik olarak "çizme yok" ihlalini engelleyen geometrik kontrol mekanizması.
*   **Canlı Web Arayüzü:** Streamlit ile geliştirilmiş; görsel veya video yükleyerek anında denetim yapabilen, modern ve kullanıcı dostu premium arayüz.
*   **Esnek Denetim:** Arayüz üzerinden istenilen zorunlu ekipmanları (örn. sadece baret ve yelek) açıp kapatabilme.

---

## 🏗️ Kullanılan Teknolojiler

*   **Derin Öğrenme / Modeller:** PyTorch, Ultralytics YOLO, TorchVision
*   **Görüntü İşleme:** OpenCV, NumPy
*   **Web Arayüzü:** Streamlit
*   **Veri Seti:** 11 Sınıflı PPE Kit Detection Dataset (Baret, Yelek, Eldiven, Gözlük, Çizme ve bu ekipmanların eksiklik durumları)

---

## ⚙️ Kurulum ve Çalıştırma

Projeyi yerel makinenizde çalıştırmak için aşağıdaki adımları izleyebilirsiniz.

### 1. Projeyi Klonlayın
```bash
git clone https://github.com/kullaniciadiniz/ppe-detection.git
cd ppe-detection
```

### 2. Sanal Ortam Oluşturun ve Aktif Edin
**Windows için:**
```powershell
python -m venv ppe.venv
.\ppe.venv\Scripts\activate
```
**Linux/Mac için:**
```bash
python3 -m venv ppe.venv
source ppe.venv/bin/activate
```

### 3. Gerekli Kütüphaneleri Yükleyin
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install ultralytics streamlit opencv-python pillow
```

### 4. Modelleri Ekleyin
Eğitilmiş model ağırlıklarını (`best.pt` ve `faster_rcnn_ppe.pth`) projenin kök dizinindeki ilgili klasörlere yerleştirmelisiniz:
*   YOLOv8 ağırlıkları: `runs/detect/results/yolov8m_ppe/weights/best.pt`
*   Faster R-CNN ağırlıkları: `results/faster_rcnn_ppe.pth`

### 5. Web Arayüzünü Başlatın
```bash
streamlit run app.py
```
Komut çalıştıktan sonra tarayıcınızda otomatik olarak `http://localhost:8501` adresinde arayüz açılacaktır.

---

## 📊 Performans Karşılaştırması

Test veri seti üzerindeki sonuçlara göre modellerin karşılaştırması:

| Özellik | YOLOv8m | Faster R-CNN (ResNet-50) |
| :--- | :--- | :--- |
| **Model Boyutu** | ~52 MB | ~166 MB |
| **Parametre Sayısı** | 25.8 M | 41.3 M |
| **Doğruluk (mAP@50)** | **%84.5** | %78.2 |
| **GPU Çıkarım Hızı** | **15 - 20 ms** | 80 - 120 ms |
| **Önerilen Kullanım** | Gerçek zamanlı kamera akışları | Karmaşık arka planlar ve statik görseller |

---

## 📁 Proje Klasör Yapısı
ppe-detection/
├── app.py                         # Streamlit web arayüzü dosyası
├── train_yolo.py                  # YOLOv8m eğitim scripti
├── train_faster_rcnn.py           # Faster R-CNN eğitim scripti
├── test_yolo.py                   # YOLOv8 test scripti
├── test_faster_rcnn.py            # Faster R-CNN test scripti
├── check_class_5.py               # Veri seti doğrulama aracı
├── data/                          # Veri seti (images/, labels/, data.yaml)
├── runs/                          # YOLOv8 eğitim çıktıları ve model ağırlığı
└── results/                       # Faster R-CNN çıktıları ve test sonuçları
