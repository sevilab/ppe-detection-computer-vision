from ultralytics import YOLO
import glob
import os
import cv2
import random
import numpy as np
import datetime
from ultralytics import YOLO

def get_intersection_area(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    return max(0, xB - xA) * max(0, yB - yA)

def draw_text_with_background(img, text, position, font_scale=0.6, font_thickness=2):
    # Yazının arkasına okunabilir olması için siyah şeffaf bir arka plan çizer
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size, _ = cv2.getTextSize(text, font, font_scale, font_thickness)
    text_w, text_h = text_size
    x, y = position
    
    # Siyah arka plan
    overlay = img.copy()
    cv2.rectangle(overlay, (x - 5, y - text_h - 5), (x + text_w + 5, y + 5), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    
    # Yazıyı kırmızı renkle ekle
    cv2.putText(img, text, (x, y), font, font_scale, (0, 0, 255), font_thickness)

def main():
    model_path = 'runs/detect/results/yolov8m_ppe/weights/best.pt'
    if not os.path.exists(model_path):
        print(f"HATA: Model dosyası bulunamadı! ({model_path})")
        return

    model = YOLO(model_path)
    print("Model başarıyla yüklendi!")

    test_images = glob.glob('data/images/test/*.jpg') + glob.glob('data/images/test/*.jpeg')
    random_images = random.sample(test_images, min(3, len(test_images)))
    print(f"\nRastgele {len(random_images)} görsel 'Akıllı Algoritma' ile test ediliyor...\n")
    
    results = model.predict(source=random_images, conf=0.4, save=False)
    
    output_dir = 'results/test_predictions'
    os.makedirs(output_dir, exist_ok=True)
            
    # Saniyelik zaman damgası alıyoruz (en son gelenlerin sıralamada üstte çıkması için)
    zaman_damgasi = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    for i, result in enumerate(results):
        orijinal_isim = os.path.basename(random_images[i])
        yeni_isim = f"{zaman_damgasi}_{orijinal_isim}"
        
        print(f"--- {orijinal_isim} Sonuçları ---")
        
        img_drawn = result.plot()
        
        boxes_data = result.boxes.xyxy.cpu().numpy()
        classes_data = result.boxes.cls.cpu().numpy()
        
        persons = []
        equipments = {'helmet': [], 'vest': [], 'boots': [], 'goggles': [], 'gloves': []}
        
        for box, cls_id in zip(boxes_data, classes_data):
            cls_name = model.names[int(cls_id)]
            if cls_name == 'person':
                persons.append(box)
            elif cls_name in equipments:
                equipments[cls_name].append(box)
        
        # 2. Aşama: Her insan için üzerinde ekipman var mı kontrol et
        kurala_uygun_kisi_sayisi = 0
        gorsel_uyarilari = []
        
        for p_idx, person_box in enumerate(persons):
            eksik_var = False
            uyarilar = []
            
            p_x_min, p_y_min, p_x_max, p_y_max = person_box
            person_h = p_y_max - p_y_min
            person_w = p_x_max - p_x_min
            
            # Varsayılan aranacak ekipmanlar (Genişletildi: Baret, Yelek, Gözlük, Eldiven)
            aranacak_ekipmanlar = ['helmet', 'vest', 'goggles', 'gloves']
            
            # YARIM BEDEN (HALF-BODY) TESPİTİ
            is_half_body = False
            
            # 1. Kriter: En/Boy Oranı (Boyu, enine göre çok uzun değilse muhtemelen bacaklar yoktur)
            if (person_h / (person_w + 1e-5)) < 2.2:
                is_half_body = True
                
            # 2. Kriter: Yelek kutusunun bittiği yer insanın bittiği yere çok yakınsa (Bacaklar kesilmiştir)
            for vest_box in equipments['vest']:
                if get_intersection_area(person_box, vest_box) > 0:
                    vest_y_max = vest_box[3]
                    # Yelek, insan boyunun alt %25'lik kısmına kadar iniyorsa bu kesinlikle yarım bedendir
                    if (p_y_max - vest_y_max) < (person_h * 0.25):
                        is_half_body = True
                        break
            
            # Siyah çerçeve (padding) ile eklenmiş resimlerde alt sınır kontrolü
            img_h = img_drawn.shape[0]
            if p_y_max > (img_h * 0.95):
                is_half_body = True
                
            # Eğer yarım beden değilse, çizme de ara
            if not is_half_body:
                aranacak_ekipmanlar.append('boots')
            
            # Ekipmanları kontrol et
            for eq_name in aranacak_ekipmanlar:
                eq_found = False
                for eq_box in equipments[eq_name]:
                    if get_intersection_area(person_box, eq_box) > 0:
                        eq_found = True
                        break
                
                if not eq_found:
                    uyarilar.append(eq_name)
                    eksik_var = True
            
            if eksik_var:
                tr_isimler = {
                    'helmet': 'Baret', 
                    'vest': 'Yelek', 
                    'boots': 'Cizme',
                    'goggles': 'Gozluk',
                    'gloves': 'Eldiven'
                }
                eksik_isimleri = ", ".join([tr_isimler[x] for x in uyarilar])
                mesaj = f"KISI {p_idx+1} EKSIK: {eksik_isimleri}"
                gorsel_uyarilari.append(mesaj)
                print(f"[UYARI] (Kişi {p_idx+1}): Eksik KKD tespit edildi! Yoksun Ekipmanlar -> {eksik_isimleri}")
            else:
                kurala_uygun_kisi_sayisi += 1
                
        if len(persons) > 0 and kurala_uygun_kisi_sayisi == len(persons):
            print("[BASARILI] Görseldeki tüm personeller İSG kurallarına tamamen uygun!\n")
            draw_text_with_background(img_drawn, "TUM PERSONELLER UYGUN", (10, img_drawn.shape[0] - 20), font_scale=0.7)
        elif len(persons) == 0:
            print("[BILGI] Görselde insan tespit edilemedi.\n")
        else:
            print("")
            # Her bir uyarıyı resmin sol alt köşesine alt alta yazdır
            y_offset = img_drawn.shape[0] - 20
            # Ters çeviriyoruz ki alttan yukarı doğru yazsın
            for mesaj in reversed(gorsel_uyarilari):
                draw_text_with_background(img_drawn, mesaj, (10, y_offset))
                y_offset -= 30 # Bir üst satıra geç

        # İşlem bitince kendi özel kaydetme yolumuza cv2 ile yazdırıyoruz (Tarih damgalı yeni isimle)
        kayit_yolu = os.path.join(output_dir, yeni_isim)
        cv2.imwrite(kayit_yolu, img_drawn)

    print(f"Test bitti! Tüm çizilmiş görseller '{output_dir}' klasörüne kaydedildi.")

if __name__ == '__main__':
    main()
