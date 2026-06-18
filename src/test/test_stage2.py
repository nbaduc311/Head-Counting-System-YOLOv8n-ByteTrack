"""
File: test_stage2.py
Chức năng: Kiểm tra hiệu năng của mô hình Stage 2 (Fine-tuned).
Chi tiết: Chạy dự đoán trên video test để đánh giá độ chính xác cuối cùng của hệ thống sau khi đã tinh chỉnh.
"""
import os
from ultralytics import YOLO

def main():
    # 1. Xác định đường dẫn
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
    os.chdir(PROJECT_ROOT)

    # 2. Load "bộ não" TINH HOA của Giai đoạn 2
    model_path = os.path.join(PROJECT_ROOT, 'models', 'stage2', 'weights', 'best.pt')
    
    if not os.path.exists(model_path):
        print(f"[LỖI] Không tìm thấy file {model_path}")
        return
        
    model = YOLO(model_path)

    # 3. Trỏ tới video 1 phút vừa cắt
    source_path = os.path.join(PROJECT_ROOT, 'data', 'raw_videos', 'video_test_1p0s.mp4')
    output_dir = os.path.join(PROJECT_ROOT, 'outputs')
    
    print(f"[INFO] Bắt đầu test mô hình Stage 2 trên video: {source_path}")

    # 4. Chạy dự đoán (Inference)
    results = model.predict(
        source=source_path,
        save=True,          
        project=output_dir,  
        name='test_stage2', # Lưu vào outputs/test_stage2/
        conf=0.4,           # Tăng ngưỡng tự tin lên 40% vì mô hình giờ đã rất xịn
        imgsz=640,          
        device=0            
    )

    print("\n[THÀNH CÔNG] Đã test xong Giai đoạn 2!")
    print(f"-> Hãy mở thư mục: {os.path.join(output_dir, 'test_stage2')} để xem video kết quả nhé.")

if __name__ == "__main__":
    main()