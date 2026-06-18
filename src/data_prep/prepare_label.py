"""
File: prepare_label.py
Chức năng: Trích xuất khung hình từ video và chuẩn bị nhãn gốc.
Chi tiết: Đọc file video thô và file nhãn .top (TownCentre), trích xuất ảnh theo FPS chỉ định và tạo file JSON Labelme tương ứng.
"""
import os
import cv2
import json

# ==========================================
# CẤU HÌNH ĐƯỜNG DẪN VÀ THÔNG SỐ
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
VIDEO_PATH = os.path.join(BASE_DIR, "data/raw_videos/TownCentreXVID.mp4")
# KIỂM TRA KỸ ĐƯỜNG DẪN NÀY:
TOP_FILE_PATH = os.path.join(BASE_DIR, "data/raw_videos/TownCentre-groundtruth.top") 
OUTPUT_DIR = os.path.join(BASE_DIR, "data/custom_dataset/labelme_workspace")

TARGET_FPS = 2  # Số frame muốn lấy trong 1 giây

# ==========================================
# HÀM XỬ LÝ
# ==========================================
def parse_top_file(top_path):
    """
    Đọc file .top chuyên biệt cho TownCentre Dataset
    Cấu trúc: PersonID, FrameID, HeadValid, BodyValid, Head_xmin, Head_ymin, Head_xmax, Head_ymax, ...
    """
    annotations = {}
    if not os.path.exists(top_path):
        print(f"CẢNH BÁO: Không tìm thấy file {top_path}.")
        return annotations

    with open(top_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            
            # File của TownCentre có 12 cột, nhưng ta chỉ cần check tới cột 8 là đủ lấy Head Bbox
            if len(parts) < 8: continue 
            
            # Thay đổi quan trọng dựa trên phân tích của bạn:
            track_id = int(float(parts[0]))  # Cột 1 (Index 0)
            frame_id = int(float(parts[1]))  # Cột 2 (Index 1)
            head_valid = int(float(parts[2])) # Cột 3 (Index 2)
            
            # Bỏ qua nếu frame âm hoặc cờ báo hiệu không nhìn thấy đầu (Head Valid == 0)
            if frame_id < 0 or head_valid == 0: 
                continue
            
            try:
                # Lấy tọa độ của Head (Cột 5, 6, 7, 8 tương ứng với Index 4, 5, 6, 7)
                x_min = float(parts[4])
                y_min = float(parts[5])
                x_max = float(parts[6])
                y_max = float(parts[7])
            except ValueError:
                continue 
            
            class_name = "head" 

            if frame_id not in annotations:
                annotations[frame_id] = []
                
            annotations[frame_id].append({
                "label": class_name,
                "points": [[x_min, y_min], [x_max, y_max]]
            })
            
    print(f"Đã đọc nhãn thành công cho {len(annotations)} frames từ file TownCentre!")
    return annotations

def create_labelme_json(image_filename, bboxes, image_width, image_height, output_path):
    """Tạo file JSON chuẩn format của Labelme."""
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
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. Parse dữ liệu từ file .top
    top_annotations = parse_top_file(TOP_FILE_PATH)
    
    if len(top_annotations) == 0:
        print("DỪNG LẠI: Không đọc được dữ liệu nhãn nào. Vui lòng kiểm tra lại đường dẫn file .top!")
        return

    # 2. Xử lý Video
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"LỖI: Không thể mở video {VIDEO_PATH}")
        return

    fps_goc = cap.get(cv2.CAP_PROP_FPS)
    if fps_goc <= 0: fps_goc = 25  
    
    frame_interval = max(1, int(fps_goc / TARGET_FPS))
    
    frame_id = 0
    saved_count = 0
    json_count = 0
    
    print(f"Bắt đầu trích xuất (Lấy 1 frame mỗi {frame_interval} frames để đạt {TARGET_FPS} fps)...")
    
    while True:
        ret, frame = cap.read()
        if not ret or frame_id >= 6000: # Dừng sau 4 phút (6000 frames tại 25 fps)
            break
            
        if frame_id % frame_interval == 0:
            height, width = frame.shape[:2]
            
            base_name = f"frame_{frame_id:06d}"
            img_filename = f"{base_name}.jpg"
            json_filename = f"{base_name}.json"
            
            img_path = os.path.join(OUTPUT_DIR, img_filename)
            json_path = os.path.join(OUTPUT_DIR, json_filename)
            
            # Lưu ảnh
            cv2.imwrite(img_path, frame)
            saved_count += 1
            
            # Nếu frame này có nhãn -> Lưu JSON
            if frame_id in top_annotations:
                create_labelme_json(img_filename, top_annotations[frame_id], width, height, json_path)
                json_count += 1
            
            if saved_count % 50 == 0:
                print(f"Đã xuất {saved_count} ảnh và {json_count} file JSON...")
                
        frame_id += 1

    cap.release()
    print(f"\nHoàn tất! Đã trích xuất {saved_count} ảnh và tạo {json_count} file JSON.")

if __name__ == "__main__":
    main()