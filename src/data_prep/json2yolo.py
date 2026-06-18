"""
File: json2yolo.py
Chức năng: Chuyển đổi định dạng nhãn từ Labelme (JSON) sang YOLO (TXT).
Chi tiết: Tính toán chuẩn hóa tọa độ và chia tập dữ liệu thành hai phần Train và Val theo tỷ lệ cấu hình.
"""
import os
import json
import shutil

# ==========================================
# CẤU HÌNH ĐƯỜNG DẪN
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
WORKSPACE_DIR = os.path.join(BASE_DIR, "data/custom_dataset/labelme_workspace")
OUTPUT_DIR = os.path.join(BASE_DIR, "data/custom_dataset")

# Tỷ lệ chia Train / Val (80% / 20%)
TRAIN_RATIO = 0.8 

# Class ID (Trong YOLO, class đầu tiên bắt đầu bằng số 0)
CLASS_MAPPING = {"head": 0}

def convert_labelme_to_yolo(points, img_width, img_height):
    """Tính toán chuyển đổi từ JSON [x1, y1, x2, y2] sang YOLO [x_center, y_center, width, height]"""
    x1, y1 = points[0]
    x2, y2 = points[1]
    
    # Tính tọa độ trung tâm và kích thước
    bbox_width = abs(x2 - x1)
    bbox_height = abs(y2 - y1)
    x_center = min(x1, x2) + (bbox_width / 2)
    y_center = min(y1, y2) + (bbox_height / 2)
    
    # Chuẩn hóa về tỷ lệ 0 - 1
    x_center /= img_width
    y_center /= img_height
    bbox_width /= img_width
    bbox_height /= img_height
    
    return x_center, y_center, bbox_width, bbox_height

def main():
    # 1. Tạo các thư mục đích chuẩn YOLO
    for split in ['train', 'val']:
        os.makedirs(os.path.join(OUTPUT_DIR, f"images/{split}"), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, f"labels/{split}"), exist_ok=True)

    # 2. Lấy danh sách file JSON và sắp xếp theo đúng thứ tự thời gian (tên frame)
    json_files = sorted([f for f in os.listdir(WORKSPACE_DIR) if f.endswith('.json')])
    total_files = len(json_files)
    
    if total_files == 0:
        print("LỖI: Không tìm thấy file JSON nào trong labelme_workspace!")
        return

    # 3. Tính toán mốc chia dữ liệu
    split_index = int(total_files * TRAIN_RATIO)
    train_files = json_files[:split_index]
    val_files = json_files[split_index:]
    
    print(f"Tổng số ảnh: {total_files}")
    print(f"-> Phân bổ Train: {len(train_files)} ảnh (80% đầu)")
    print(f"-> Phân bổ Val: {len(val_files)} ảnh (20% cuối)")

    # 4. Hàm xử lý copy & convert
    def process_files(file_list, split_name):
        for json_filename in file_list:
            json_path = os.path.join(WORKSPACE_DIR, json_filename)
            img_filename = json_filename.replace('.json', '.jpg')
            img_path = os.path.join(WORKSPACE_DIR, img_filename)
            
            # Kiểm tra xem có ảnh đi kèm không
            if not os.path.exists(img_path):
                continue
                
            # Đọc JSON
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            img_width = data['imageWidth']
            img_height = data['imageHeight']
            
            # Tạo nội dung file YOLO .txt
            yolo_lines = []
            for shape in data['shapes']:
                label = shape['label']
                if label not in CLASS_MAPPING:
                    continue # Bỏ qua nếu vẽ nhầm tên nhãn khác
                
                class_id = CLASS_MAPPING[label]
                x_c, y_c, w, h = convert_labelme_to_yolo(shape['points'], img_width, img_height)
                
                # Định dạng YOLO: <class_id> <x_center> <y_center> <width> <height>
                yolo_lines.append(f"{class_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}")
                
            # Ghi ra file .txt
            txt_filename = json_filename.replace('.json', '.txt')
            txt_output_path = os.path.join(OUTPUT_DIR, f"labels/{split_name}", txt_filename)
            with open(txt_output_path, 'w') as f:
                f.write("\n".join(yolo_lines))
                
            # Copy ảnh sang thư mục images
            img_output_path = os.path.join(OUTPUT_DIR, f"images/{split_name}", img_filename)
            shutil.copy(img_path, img_output_path)

    # 5. Thực thi
    process_files(train_files, 'train')
    process_files(val_files, 'val')
    
    print("\nHoàn tất! Dữ liệu đã sẵn sàng để train YOLOv26.")

if __name__ == "__main__":
    main()