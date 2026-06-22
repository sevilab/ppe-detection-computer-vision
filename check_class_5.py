import os
import glob
import cv2

# Define paths
label_files = glob.glob('data/labels/train/*.txt')
output_dir = 'results'
os.makedirs(output_dir, exist_ok=True)

count = 0
for label_file in label_files:
    with open(label_file, 'r') as f:
        lines = f.readlines()
    
    # Check if class 5 is in this label file
    has_class_5 = False
    class_5_boxes = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 5 and parts[0] == '5':
            has_class_5 = True
            class_5_boxes.append([float(x) for x in parts[1:]])
            
    if has_class_5:
        # Construct image path
        base_name = os.path.basename(label_file).replace('.txt', '.jpg')
        img_path = os.path.join('data/images/train', base_name)
        
        if os.path.exists(img_path):
            img = cv2.imread(img_path)
            h, w, _ = img.shape
            
            # Draw boxes
            for box in class_5_boxes:
                x_center, y_center, width, height = box
                x1 = int((x_center - width / 2) * w)
                y1 = int((y_center - height / 2) * h)
                x2 = int((x_center + width / 2) * w)
                y2 = int((y_center + height / 2) * h)
                
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3) # Red box
                cv2.putText(img, 'Class 5', (x1, max(y1 - 10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            
            # Save the image
            out_path = os.path.join(output_dir, f'class_5_sample_{count}.jpg')
            cv2.imwrite(out_path, img)
            print(f"Saved: {out_path}")
            
            count += 1
            if count >= 3:
                break
