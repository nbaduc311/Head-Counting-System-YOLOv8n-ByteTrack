"""
File: check_data_quality.py
Chức năng: Kiểm tra chất lượng dữ liệu sau khi gán nhãn.
Chi tiết: Kiểm tra tính nhất quán giữa ảnh và nhãn, định dạng YOLO, và vẽ thử bounding box lên ảnh mẫu để rà soát.
"""
import os
import cv2
import random
import numpy as np
from pathlib import Path

# Cấu hình đường dẫn
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
EXT_DATA_DIR = os.path.join(BASE_DIR, "data/external_dataset")
OUTPUT_CHECK_DIR = os.path.join(BASE_DIR, "outputs/data_check")

def check_dataset(split="train"):
    img_dir = os.path.join(EXT_DATA_DIR, f"images/{split}")
    label_dir = os.path.join(EXT_DATA_DIR, f"labels/{split}")
    
    if not os.path.exists(img_dir) or not os.path.exists(label_dir):
        print(f"Bỏ qua {split}: Thư mục không tồn tại.")
        return

    img_files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    label_files = sorted([f for f in os.listdir(label_dir) if f.endswith('.txt')])
    
    print(f"\n--- Kiểm tra tập {split} ---")
    print(f"Số lượng ảnh: {len(img_files)}")
    print(f"Số lượng file label: {len(label_files)}")
    
    # 1. Kiểm tra sự khớp nhau giữa ảnh và nhãn
    img_names = {os.path.splitext(f)[0] for f in img_files}
    label_names = {os.path.splitext(f)[0] for f in label_files}
    
    missing_labels = img_names - label_names
    extra_labels = label_names - img_names
    
    if missing_labels:
        print(f"CẢNH BÁO: Có {len(missing_labels)} ảnh thiếu file label (ví dụ: {list(missing_labels)[:3]})")
    if extra_labels:
        print(f"CẢNH BÁO: Có {len(extra_labels)} file label không có ảnh tương ứng (ví dụ: {list(extra_labels)[:3]})")

    # 2. Kiểm tra định dạng và tọa độ
    invalid_files = 0
    for lbl in label_files:
        path = os.path.join(label_dir, lbl)
        with open(path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    invalid_files += 1
                    break
                try:
                    vals = [float(x) for x in parts[1:]]
                    if any(v < 0 or v > 1 for v in vals):
                        invalid_files += 1
                        break
                except ValueError:
                    invalid_files += 1
                    break
    
    if invalid_files:
        print(f"CẢNH BÁO: Có {invalid_files} file label có định dạng hoặc tọa độ không hợp lệ.")
    else:
        print("Tất cả file label có định dạng hợp lệ (YOLO format).")

    # 3. Visualize ngẫu nhiên để kiểm tra mắt
    os.makedirs(OUTPUT_CHECK_DIR, exist_ok=True)
    samples = random.sample(img_files, min(10, len(img_files)))
    print(f"Đang tạo {len(samples)} ảnh mẫu trong {OUTPUT_CHECK_DIR}...")
    
    for img_name in samples:
        img_path = os.path.join(img_dir, img_name)
        label_path = os.path.join(label_dir, os.path.splitext(img_name)[0] + ".txt")
        
        if not os.path.exists(label_path):
            continue
            
        img = cv2.imread(img_path)
        h, w = img.shape[:2]
        
        with open(label_path, 'r') as f:
            for line in f:
                cls, x, y, bw, bh = map(float, line.strip().split())
                # Chuyển từ normalized sang pixel
                x1 = int((x - bw/2) * w)
                y1 = int((y - bh/2) * h)
                x2 = int((x + bw/2) * w)
                y2 = int((y + bh/2) * h)
                
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, f"cls:{int(cls)}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        cv2.imwrite(os.path.join(OUTPUT_CHECK_DIR, f"{split}_{img_name}"), img)

if __name__ == "__main__":
    check_dataset("train")
    check_dataset("val")
    print("\nKiểm tra hoàn tất. Vui lòng xem ảnh trong thư mục outputs/data_check để xác nhận độ chính xác của nhãn.")
