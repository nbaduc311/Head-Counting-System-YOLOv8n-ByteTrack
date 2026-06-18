"""
File: count_people.py
Chức năng: Ứng dụng chính - Tracking và Đếm người qua vạch.
Chi tiết: Kết hợp YOLOv8 và ByteTrack để theo dõi đầu người, sử dụng tích chéo để đếm số lượng người đi qua đường kẻ chéo trên video.
"""
import cv2
import os
import time
from ultralytics import YOLO

def main():
    # ==========================================
    # 1. CẤU HÌNH ĐƯỜNG DẪN DỰ ÁN
    # ==========================================
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
    os.chdir(PROJECT_ROOT)

    # Load mô hình xịn nhất từ Giai đoạn 2
    model_path = os.path.join(PROJECT_ROOT, 'models', 'stage2', 'weights', 'best.pt')
    model = YOLO(model_path)

    # Nguồn video test 1.5 phút
    source_path = os.path.join(PROJECT_ROOT, 'data', 'raw_videos', 'video_test_1p30s.mp4')
    output_path = os.path.join(PROJECT_ROOT, 'outputs', 'counted_video.avi')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # ==========================================
    # 2. KHỞI TẠO VIDEO XỬ LÝ
    # ==========================================
    cap = cv2.VideoCapture(source_path)
    if not cap.isOpened():
        print(f"[LỖI] Không thể đọc video tại: {source_path}")
        return

    # Lấy thông số video để thiết lập VideoWriter
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    # ==========================================
    # 3. THIẾT LẬP THÔNG SỐ ĐẾM (DIAGONAL COUNTING LINE)
    # ==========================================
    # Vẽ đường chéo từ góc trên-trái xuống dưới-phải (từ trái sang phải)
    LINE_START = (0, int(h * 0.25))
    LINE_END = (w, int(h * 0.75))
    
    # Hàm xác định phía của một điểm (x, y) đối với đường thẳng (LINE_START -> LINE_END)
    # Sử dụng tích chéo (cross product).
    # Trả về True nếu thuộc Nửa mặt phẳng A (Phía trên-phải), False nếu thuộc Nửa mặt phẳng B (Phía dưới-trái)
    def get_side(point):
        x, y = point
        x1, y1 = LINE_START
        x2, y2 = LINE_END
        return (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1) > 0

    # Từ điển lưu lại trạng thái phía cũ (True/False) của từng ID để xét chiều di chuyển
    track_history = {} 
    
    # Biến đếm
    count_in = 0  # Đi từ phía A (trên/phải) sang phía B (dưới/trái)
    count_out = 0 # Đi từ phía B (dưới/trái) sang phía A (trên/phải)

    # Kiểm tra xem hệ thống có màn hình hiển thị trực tiếp được không (để tránh lỗi trên SSH/headless server)
    show_live = "DISPLAY" in os.environ
    if show_live:
        print("[INFO] Phát hiện giao diện đồ họa. Sẽ mở cửa sổ hiển thị trực tiếp video.")
        print("[INFO] Hướng dẫn: Nhấn phím 'q' trên cửa sổ video để dừng sớm.")
    else:
        print("[INFO] Không phát hiện giao diện đồ họa (Headless). Sẽ lưu video vào file đầu ra mà không hiển thị cửa sổ trực tiếp.")

    print("[INFO] Bắt đầu xử lý Tracking & Counting. Vui lòng chờ...")

    # ==========================================
    # 4. VÒNG LẶP XỬ LÝ TỪNG KHUNG HÌNH
    # ==========================================
    frame_count = 0
    prev_time = time.time()
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1

        # Chạy model YOLO + ByteTrack (persist=True giữ cho ID không bị reset giữa các frame)
        # Sử dụng custom tracker config với track_buffer lớn hơn để tránh đổi ID khi bị che khuất
        # conf=0.1 để cho phép ByteTrack tự nhận diện hộp có độ tin cậy thấp (stage 2 association)
        # imgsz=640 để đồng bộ với kích thước ảnh lúc huấn luyện nhằm tăng độ chính xác
        bytetrack_cfg = os.path.join(PROJECT_ROOT, 'configs', 'custom_bytetrack.yaml')
        results = model.track(frame, tracker=bytetrack_cfg, persist=True, conf=0.1, imgsz=640, verbose=False)
        
        # Vẽ vạch đếm người mặc định (Màu đỏ, độ dày 3)
        cv2.line(frame, LINE_START, LINE_END, (0, 0, 255), 3)

        # Kiểm tra xem có người nào trong frame không (có sinh ra mảng ID không)
        if results[0].boxes is not None and results[0].boxes.id is not None:
            # Lấy tọa độ hộp và danh sách ID
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()

            for box, track_id in zip(boxes, track_ids):
                x1, y1, x2, y2 = box
                
                # Tính tâm của cái đầu
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                # Xác định phía hiện tại của người này đối với đường kẻ
                current_side = get_side((cx, cy))

                # Đặt màu sắc bounding box dựa trên phía:
                # - Phía A (True): Xanh lá Neon (0, 255, 127)
                # - Phía B (False): Hồng Neon/Tím (255, 0, 255)
                color = (0, 255, 127) if current_side else (255, 0, 255)

                # Vẽ điểm tâm và hộp Bounding Box với màu tương ứng
                cv2.circle(frame, (cx, cy), 5, color, -1)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.putText(frame, f"ID: {track_id}", (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # --- LOGIC ĐẾM NGƯỜI CHÉO VẠCH ---
                if track_id not in track_history:
                    # Nếu là ID mới xuất hiện, ghi nhớ phía hiện tại
                    track_history[track_id] = current_side
                else:
                    prev_side = track_history[track_id]
                    
                    # Nếu đi từ phía A sang phía B (True -> False) -> Đếm IN
                    if prev_side and not current_side:
                        count_in += 1
                        cv2.line(frame, LINE_START, LINE_END, (0, 255, 127), 5) # Vạch lóe xanh lá Neon
                        
                    # Nếu đi từ phía B sang phía A (False -> True) -> Đếm OUT
                    elif not prev_side and current_side:
                        count_out += 1
                        cv2.line(frame, LINE_START, LINE_END, (255, 0, 255), 5) # Vạch lóe hồng Neon
                        
                    # Cập nhật lại phía mới nhất
                    track_history[track_id] = current_side

        # Tính toán FPS hiện tại
        curr_time = time.time()
        fps_measured = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0.0
        prev_time = curr_time

        # Hiển thị bảng đếm số lượng trên góc màn hình (mở rộng chiều cao lên 140 để vẽ thêm FPS)
        cv2.rectangle(frame, (10, 10), (350, 140), (0, 0, 0), -1)
        cv2.putText(frame, f"IN (A -> B): {count_in}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 127), 3)
        cv2.putText(frame, f"OUT (B -> A): {count_out}", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 3)
        cv2.putText(frame, f"FPS: {fps_measured:.1f}", (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        out.write(frame)

        # Hiển thị trực tiếp video lên màn hình nếu có giao diện đồ họa
        if show_live:
            cv2.imshow("Head Counting System - YOLOv26 + ByteTrack", frame)
            # Chờ 1 mili giây và kiểm tra xem có nhấn nút 'q' để kết thúc sớm không
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n[INFO] Đã dừng chương trình sớm bởi người dùng.")
                break
        
        if frame_count % 100 == 0:
            print(f" -> Đã xử lý {frame_count} frames...")

    cap.release()
    out.release()
    if show_live:
        cv2.destroyAllWindows()

    print("\n[THÀNH CÔNG] Đã xuất video đếm người thành công!")
    print(f"-> Hãy mở file: {output_path} để xem kết quả.")

if __name__ == "__main__":
    main()