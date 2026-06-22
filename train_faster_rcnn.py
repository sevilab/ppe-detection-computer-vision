import os
import glob
import torch
import cv2
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

class PPEDataset(Dataset):
    def __init__(self, img_dir, label_dir):
        self.img_dir = img_dir
        self.label_dir = label_dir
        # .jpg ve .jpeg formatındaki tüm görselleri alıyoruz
        self.imgs = list(sorted(glob.glob(os.path.join(img_dir, '*.jpg')) + glob.glob(os.path.join(img_dir, '*.jpeg'))))

    def __getitem__(self, idx):
        img_path = self.imgs[idx]
        img_name = os.path.basename(img_path)
        label_path = os.path.join(self.label_dir, os.path.splitext(img_name)[0] + '.txt')

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, _ = img.shape
        
        boxes = []
        labels = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) == 5:
                        c, x_c, y_c, bw, bh = [float(p) for p in parts]
                        # YOLO formatını Faster R-CNN formatına (x_min, y_min, x_max, y_max) çevirme
                        x_min = (x_c - bw / 2) * w
                        y_min = (y_c - bh / 2) * h
                        x_max = (x_c + bw / 2) * w
                        y_max = (y_c + bh / 2) * h
                        
                        # Faster R-CNN'de kutu koordinatlarının kesinlikle geçerli (pozitif alan) olması gerekir
                        # (Aksi takdirde PyTorch hata fırlatıp eğitimi durdurur)
                        if x_max > x_min and y_max > y_min:
                            boxes.append([x_min, y_min, x_max, y_max])
                            # Faster R-CNN 0. sınıfı her zaman arkaplan (background) olarak kabul eder.
                            # Bu yüzden YOLO'daki tüm sınıf numaralarına +1 ekliyoruz.
                            labels.append(int(c) + 1) 

        if len(boxes) > 0:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        else:
            boxes = torch.empty((0, 4), dtype=torch.float32)
            labels = torch.empty((0,), dtype=torch.int64)
            
        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        
        # Görseli PyTorch tensorüne çevirme (CHW formatı ve 0-1 arası normalizasyon)
        img = torch.as_tensor(img, dtype=torch.float32).permute(2, 0, 1) / 255.0
        
        return img, target

    def __len__(self):
        return len(self.imgs)

def get_model(num_classes):
    # Önceden eğitilmiş ResNet-50 tabanlı Faster R-CNN yükleme
    # VRAM (Ekran Kartı Belleği) yetmediği için varsayılan 800 piksel boyutunu 640'a düşürüyoruz
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights='DEFAULT', min_size=640, max_size=640)
    # Sınıflandırıcı başlığını (classifier head) kendi sınıf sayımıza göre değiştirme
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model

def collate_fn(batch):
    return tuple(zip(*batch))

def main():
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    
    dataset = PPEDataset('data/images/train', 'data/labels/train')
    
    # DİKKAT: RTX 2050 (4GB VRAM) için batch_size=4 çok büyük geldi. CUDA Out of Memory hatasını önlemek için 2'ye düşürdük!
    data_loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate_fn, num_workers=2)
    
    # 11 KKD Sınıfı + 1 Arkaplan Sınıfı = Toplam 12 Sınıf
    num_classes = 12
    model = get_model(num_classes)
    model.to(device)
    
    # Optimizasyon ayarları
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
    
    num_epochs = 30 # Karşılaştırmanın bilimsel ve adil olması için tur sayısını 30'a çıkardık
    
    print(f"Faster R-CNN Eğitimi {device} üzerinde başlıyor...")
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        for i, (images, targets) in enumerate(data_loader):
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            # Kaybı hesapla
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            # Geri yayılım (Backpropagation)
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            
            epoch_loss += losses.item()
            if i % 50 == 0:
                print(f"Epoch {epoch+1}/{num_epochs}, Adım {i}, Loss: {losses.item():.4f}")
                
        print(f"--- Epoch {epoch+1} tamamlandı. Ortalama Loss: {epoch_loss/len(data_loader):.4f} ---")
        
    os.makedirs('results', exist_ok=True)
    torch.save(model.state_dict(), "results/faster_rcnn_ppe.pth")
    print("Eğitim bitti, model 'results/faster_rcnn_ppe.pth' olarak kaydedildi.")

if __name__ == '__main__':
    main()
