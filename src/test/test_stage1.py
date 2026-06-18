"""
File: test_stage1.py
Chức năng: Kiểm tra hiệu năng của mô hình Stage 1.
Chi tiết: Chạy dự đoán (Inference) trên video test để đánh giá khả năng nhận diện của bộ não Giai đoạn 1.
"""
import os
from ultralytics import YOLO

def main():
    # 1. Xác định đường dẫn
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
    os.chdir(PROJECT_ROOT)

    # 2. Load mô hình "Bộ não" Giai đoạn 1 vừa train xong
    model_path = os.path.join(PROJECT_ROOT, 'models', 'stage1', 'weights', 'best.pt')
    model = YOLO(model_path)

    # 3. Chọn nguồn test (Video Town Centre)
    source_path = os.path.join(PROJECT_ROOT, 'data', 'raw_videos', 'video_test_1p0s.mp4')
    
    print(f"[INFO] Bắt đầu test mô hình trên video: {source_path}")

    output_dir = os.path.join(PROJECT_ROOT, 'outputs')

    results = model.predict(
        source=source_path,
        save=True,          
        project=output_dir,  # Truyền biến đường dẫn tuyệt đối vào đây
        name='test_stage1', 
        conf=0.35,          
        imgsz=416,          
        device=0
    )

    print("\n[THÀNH CÔNG] Đã test xong!")
    print(f"-> Hãy mở thư mục: {os.path.join(PROJECT_ROOT, 'outputs', 'test_stage1')} để xem video kết quả nhé.")

if __name__ == "__main__":
    main()