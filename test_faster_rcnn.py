import os
import glob
import cv2
import torch
import random
import numpy as np
import datetime
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

def get_intersection_area(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    return max(0, xB - xA) * max(0, yB - yA)

def draw_text_with_background(img, text, position, font_scale=0.6, font_thickness=2):
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size, _ = cv2.getTextSize(text, font, font_scale, font_thickness)
    text_w, text_h = text_size
    x, y = position
    
    overlay = img.copy()
    cv2.rectangle(overlay, (x - 5, y - text_h - 5), (x + text_w + 5, y + 5), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    cv2.putText(img, text, (x, y), font, font_scale, (0, 0, 255), font_thickness)

def get_model(num_classes):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None, min_size=640, max_size=640)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model

def main():
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model_path = 'results/faster_rcnn_ppe.pth'
    
    if not os.path.exists(model_path):
        print(f"HATA: Model dosyası henüz oluşmamış. ({model_path})")
        return

    # Sınıf İsimleri (data.yaml sırasına göre ve +1 kaydırılmış)
    class_names = [
        'background',  # 0
        'helmet',      # 1
        'gloves',      # 2
        'vest',        # 3
        'boots',       # 4
        'goggles',     # 5
        'none',        # 6
        'person',      # 7
        'no_helmet',   # 8
        'no_goggles',  # 9
        'no_gloves',   # 10
        'no_boots'     # 11
    ]
    
    # Renk Paleti (Her sınıf için farklı bir renk)
    COLORS = [
        (0, 0, 0),       # background
        (0, 255, 0),     # helmet (Yeşil)
        (255, 255, 0),   # gloves (Sarı)
        (0, 255, 255),   # vest (Turkuaz)
        (255, 0, 255),   # boots (Pembe)
        (0, 165, 255),   # goggles (Turuncu)
        (128, 128, 128), # none
        (255, 255, 255), # person (Beyaz)
        (0, 0, 255),     # no_helmet (Kırmızı)
        (0, 0, 255),     # no_goggles (Kırmızı)
        (0, 0, 255),     # no_gloves (Kırmızı)
        (0, 0, 255)      # no_boots (Kırmızı)
    ]
    
    model = get_model(num_classes=12)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    print("Faster R-CNN Modeli başarıyla yüklendi!")

    test_images = glob.glob('data/images/test/*.jpg') + glob.glob('data/images/test/*.jpeg')
    random_images = random.sample(test_images, min(3, len(test_images)))
    
    output_dir = 'results/test_faster_predictions'
    os.makedirs(output_dir, exist_ok=True)
            
    # Saniyelik zaman damgası alıyoruz (en son gelenlerin sıralamada üstte çıkması için)
    zaman_damgasi = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print(f"\nRastgele {len(random_images)} görsel Faster R-CNN ile test ediliyor...\n")

    for i, img_path in enumerate(random_images):
        orijinal_isim = os.path.basename(img_path)
        yeni_isim = f"{zaman_damgasi}_{orijinal_isim}"
        print(f"--- {orijinal_isim} Sonuçları ---")
        
        img_bgr = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_tensor = torch.as_tensor(img_rgb, dtype=torch.float32).permute(2, 0, 1) / 255.0
        img_tensor = img_tensor.unsqueeze(0).to(device)
        
        with torch.no_grad():
            prediction = model(img_tensor)[0]
            
        boxes_data = prediction['boxes'].cpu().numpy()
        scores_data = prediction['scores'].cpu().numpy()
        classes_data = prediction['labels'].cpu().numpy()
        
        img_drawn = img_bgr.copy()
        persons = []
        equipments = {'helmet': [], 'vest': [], 'boots': [], 'goggles': [], 'gloves': []}
        
        for box, score, cls_id in zip(boxes_data, scores_data, classes_data):
            if score >= 0.4:
                cls_idx = int(cls_id)
                cls_name = class_names[cls_idx]
                color = COLORS[cls_idx] if cls_idx < len(COLORS) else (255, 0, 0)
                
                x1, y1, x2, y2 = map(int, box)
                
                # Renkli kutu ve yazı
                cv2.rectangle(img_drawn, (x1, y1), (x2, y2), color, 2)
                cv2.putText(img_drawn, f"{cls_name} {score:.2f}", (x1, max(y1-5, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                if cls_name == 'person':
                    persons.append(box)
                elif cls_name in equipments:
                    equipments[cls_name].append(box)

        # 2. Aşama: Akıllı Algoritma (Intersection) Kontrolü
        img_h = img_drawn.shape[0]
        kurala_uygun_kisi_sayisi = 0
        gorsel_uyarilari = []
        
        for p_idx, person_box in enumerate(persons):
            eksik_var = False
            uyarilar = []
            
            p_x_min, p_y_min, p_x_max, p_y_max = person_box
            person_h = p_y_max - p_y_min
            person_w = p_x_max - p_x_min
            
            aranacak_ekipmanlar = ['helmet', 'vest', 'goggles', 'gloves']
            is_half_body = False
            
            if (person_h / (person_w + 1e-5)) < 2.2:
                is_half_body = True
                
            for vest_box in equipments['vest']:
                if get_intersection_area(person_box, vest_box) > 0:
                    vest_y_max = vest_box[3]
                    if (p_y_max - vest_y_max) < (person_h * 0.25):
                        is_half_body = True
                        break
            
            if p_y_max > (img_h * 0.95):
                is_half_body = True
                
            if not is_half_body:
                aranacak_ekipmanlar.append('boots')
            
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
            y_offset = img_drawn.shape[0] - 20
            for mesaj in reversed(gorsel_uyarilari):
                draw_text_with_background(img_drawn, mesaj, (10, y_offset))
                y_offset -= 30

        kayit_yolu = os.path.join(output_dir, yeni_isim)
        cv2.imwrite(kayit_yolu, img_drawn)

    print(f"Test bitti! Faster R-CNN çizimleri '{output_dir}' klasörüne kaydedildi.")

if __name__ == '__main__':
    main()
