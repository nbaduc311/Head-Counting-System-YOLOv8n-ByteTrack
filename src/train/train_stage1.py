"""
File: train_stage1.py
Chức năng: Huấn luyện mô hình YOLOv8 Giai đoạn 1.
Chi tiết: Sử dụng tập dữ liệu ngoại cảnh (External Dataset) để huấn luyện mô hình cơ sở nhận diện đầu người.
"""
import os
from ultralytics import YOLO

def main():
    # ==========================================
    # 1. TỰ ĐỘNG XÁC ĐỊNH ĐƯỜNG DẪN DỰ ÁN
    # ==========================================
    # Lấy thư mục chứa file train_stage1.py hiện tại (tức là thư mục src/)
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    
    # Lùi lại 2 cấp để ra thư mục gốc của dự án (Head-Counting-System-YOLOv26-ByteTrack)
    PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
    
    # Ép hệ thống chuyển thư mục làm việc về gốc dự án
    os.chdir(PROJECT_ROOT)
    print(f"[INFO] Thư mục gốc dự án: {PROJECT_ROOT}")

    # ==========================================
    # 2. KHỞI TẠO MÔ HÌNH (Dành cho Edge AI)
    # ==========================================
    print("[INFO] Đang khởi tạo YOLOv8 Nano...")
    # Sử dụng file trọng số yolov8n.pt có sẵn ở gốc dự án
    pretrained_path = os.path.join(PROJECT_ROOT, 'models', 'pretrained', 'yolov8n.pt')
    
    model = YOLO(pretrained_path) 

    # ==========================================
    # 3. CẤU HÌNH ĐƯỜNG DẪN DỮ LIỆU & ĐẦU RA
    # ==========================================
    data_cfg = os.path.join(PROJECT_ROOT, 'configs', 'data_stage1.yaml')
    project_dir = os.path.join(PROJECT_ROOT, 'models') # Lưu thẳng vào thư mục models/

    # ==========================================
    # 4. HUẤN LUYỆN GIAI ĐOẠN 1
    # ==========================================
    print("[INFO] Bắt đầu huấn luyện Giai đoạn 1 (External Dataset)...")
    results = model.train(
        data=data_cfg,
        epochs=50,          
        imgsz=416,          # BẮT BUỘC giữ 416 để nhẹ phần cứng lúc chạy thực tế
        batch=8,           # Nếu máy bạn báo lỗi hết VRAM, hãy giảm số này xuống 8
        device=0,           
        project=project_dir, 
        name='stage1',      # Kết quả sẽ nằm ở models/stage1/
        exist_ok=True,
        amp=True,         # Bật dòng này nếu bạn có card rời RTX để tăng tốc độ train
        workers=4,        # Trên Ubuntu, để workers cao (4 hoặc 8) sẽ giúp load ảnh cực nhanh. Không nên để 0 như máy Windows.
        cache=False,     # Cache dữ liệu trên RAM để tăng tốc độ tải ảnh trong quá trình train
    )

    print("\n[INFO] Hoàn tất Giai đoạn 1!")
    best_weights = os.path.join(project_dir, "stage1", "weights", "best.pt")
    print(f"[INFO] Trọng số xịn nhất đã được lưu tại: {best_weights}")

if __name__ == "__main__":
    main()