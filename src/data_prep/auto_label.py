"""
File: auto_label.py
Chức năng: Tự động gán nhãn (Auto-labeling) cho các khung hình chưa có nhãn.
Chi tiết: Sử dụng mô hình YOLO đã huấn luyện để dự đoán vị trí đầu người và xuất ra file JSON định dạng Labelme.
"""
import os
import cv2
import json
from ultralytics import YOLO

# ==========================================
# CẤU HÌNH ĐƯỜNG DẪN
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
WORKSPACE_DIR = os.path.join(BASE_DIR, "data/custom_dataset/labelme_workspace")

# Trỏ đến file trọng số của bạn
MODEL_PATH = os.path.join(BASE_DIR, "models/stage1/weights/best.pt") 

CONF_THRES = 0.3 

# ==========================================
# CỜ CHO PHÉP GHI ĐÈ NHÃN CŨ
# ==========================================
OVERWRITE_EXISTING = True 

def create_labelme_json(image_filename, bboxes, image_width, image_height, output_path):
    json_data = {
        "version": "5.2.1",
        "flags": {},
        "shapes": [],
        "imagePath": image_filename,
        "imageData": None,
        "imageHeight": image_height,
        "imageWidth": image_width
    }
    
    for bbox in bboxes:
        shape = {
            "label": bbox['label'],
            "points": bbox['points'],
            "group_id": None,
            "shape_type": "rectangle",
            "flags": {}
        }
        json_data["shapes"].append(shape)
        
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)

def main():
    print(f"Đang tải mô hình từ: {MODEL_PATH}")
    try:
        model = YOLO(MODEL_PATH)
    except Exception as e:
        print(f"LỖI: Không tải được mô hình.\nChi tiết: {e}")
        return

    all_files = os.listdir(WORKSPACE_DIR)
    img_files = sorted([f for f in all_files if f.endswith('.jpg')])
    
    processed_count = 0
    overwritten_count = 0
    
    print(f"Tìm thấy {len(img_files)} ảnh. Bắt đầu Auto-label toàn bộ...")
    
    for img_filename in img_files:
        img_path = os.path.join(WORKSPACE_DIR, img_filename)
        json_filename = img_filename.replace('.jpg', '.json')
        json_path = os.path.join(WORKSPACE_DIR, json_filename)
        
        # KIỂM TRA XEM CÓ CHO PHÉP GHI ĐÈ KHÔNG
        is_exist = os.path.exists(json_path)
        
        if not is_exist or (is_exist and OVERWRITE_EXISTING):
            img = cv2.imread(img_path)
            height, width = img.shape[:2]
            
            results = model.predict(img, conf=CONF_THRES, verbose=False)
            
            bboxes = []
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                bboxes.append({
                    "label": "head",
                    "points": [[x1, y1], [x2, y2]]
                })
            
            create_labelme_json(img_filename, bboxes, width, height, json_path)
            processed_count += 1
            
            if is_exist:
                overwritten_count += 1
                print(f"[Đã ghi đè] {img_filename} -> Cập nhật lại {len(bboxes)} box")
            else:
                print(f"[Nhãn mới] {img_filename} -> Tạo {len(bboxes)} box")

    print(f"\nHoàn tất! Tổng cộng đã xử lý {processed_count} ảnh.")
    print(f"Trong đó: Ghi đè sửa lỗi cho {overwritten_count} ảnh cũ.")

if __name__ == "__main__":
    main()