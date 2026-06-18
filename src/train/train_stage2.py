"""
File: train_stage2.py
Chức năng: Tinh chỉnh (Fine-tuning) mô hình YOLOv8 Giai đoạn 2.
Chi tiết: Load trọng số từ Stage 1 để huấn luyện trên tập dữ liệu cục bộ, sử dụng kỹ thuật đóng băng lớp (freezing) để tối ưu cho camera thực tế.
"""
import os
from ultralytics import YOLO

def main():
    # ==========================================
    # 1. TỰ ĐỘNG DÒ TÌM GỐC DỰ ÁN
    # ==========================================
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
    os.chdir(PROJECT_ROOT)
    
    print(f"[INFO] Bắt đầu Giai đoạn 2 - Fine-Tuning cho camera thực tế")

    # ==========================================
    # 2. LOAD BỘ NÃO CỦA GIAI ĐOẠN 1
    # ==========================================
    # QUAN TRỌNG: Chúng ta dùng best.pt của stage1 đã được huấn luyện bằng YOLOv26n
    stage1_weights = os.path.join(PROJECT_ROOT, 'models', 'stage1', 'weights', 'best.pt')
    
    if not os.path.exists(stage1_weights):
        print(f"[LỖI] Không tìm thấy trọng số Giai đoạn 1 tại: {stage1_weights}")
        return
        
    print("[INFO] Đang load trọng số học chuyển giao YOLOv26n từ Giai đoạn 1...")
    model = YOLO(stage1_weights) 

    # ==========================================
    # 3. CẤU HÌNH ĐƯỜNG DẪN STAGE 2
    # ==========================================
    # Trỏ vào file cấu hình của Town Centre
    data_cfg = os.path.join(PROJECT_ROOT, 'configs', 'data_stage2.yaml')
    project_dir = os.path.join(PROJECT_ROOT, 'models') 

    # ==========================================
    # 4. HUẤN LUYỆN FINE-TUNING (Kỹ thuật nâng cao)
    # ==========================================
    print("[INFO] Bắt đầu huấn luyện Giai đoạn 2...")
    results = model.train(
        data=data_cfg,
        epochs=50,          # 50 vòng là đủ cho 300 ảnh
        imgsz=416,          # Vẫn giữ 416 để đồng bộ
        batch=16,           # RTX 3070 Ti vẫn cân tốt
        device=0,           
        project=project_dir, 
        name='stage2',      # Kết quả lưu vào models/stage2/
        exist_ok=True,
        
        # --- THÔNG SỐ PHẦN CỨNG ---
        workers=4,          
        amp=True,           
        cache=True,         
        
        # --- CHIẾN THUẬT FINE-TUNING (QUAN TRỌNG) ---
        freeze=10,          # Đóng băng 10 lớp mạng neural đầu tiên (Backbone)
        lr0=0.001,          # Giảm tốc độ học xuống 10 lần (Mặc định là 0.01)
        lrf=0.01            # Tốc độ học cuối cùng cũng ép xuống thấp
    )

    print("\n[THÀNH CÔNG] Đã hoàn tất Fine-Tuning Giai đoạn 2!")
    best_weights = os.path.join(project_dir, "stage2", "weights", "best.pt")
    print(f"[INFO] BỘ NÃO HOÀN HẢO NHẤT đã được lưu tại: {best_weights}")

if __name__ == "__main__":
    main()