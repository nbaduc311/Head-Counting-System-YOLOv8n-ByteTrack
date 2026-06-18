# Hệ Thống Đếm Người Qua Vạch (Head Counting System) sử dụng YOLOv26 & ByteTrack

Dự án này triển khai một giải pháp đếm và theo dõi đầu người (Head Counting) theo thời gian thực dựa trên sự kết hợp giữa mô hình **YOLOv26** (phiên bản Nano tối ưu hóa cho Edge AI) và thuật toán theo dõi vật thể **ByteTrack**. Hệ thống hỗ trợ đếm người đi qua một vạch chia cắt (đường chéo) động với hiệu ứng đổi màu hiển thị sinh động và tối ưu hóa hiệu năng phần cứng.

---

## 📌 Các Tính Năng Nổi Bật

- **Quy trình huấn luyện 2 giai đoạn (Two-Stage Training)**:
  - **Stage 1 (Huấn luyện cơ sở)**: Huấn luyện trên tập dữ liệu ngoại cảnh (External Dataset) để mô hình học các đặc trưng tổng quát của đầu người.
  - **Stage 2 (Fine-Tuning nâng cao)**: Tinh chỉnh trên tập dữ liệu cục bộ bằng kỹ thuật đóng băng mạng xương sống (Backbone Freezing) và giảm tốc độ học (Learning Rate) nhằm tối ưu hóa độ chính xác cho góc camera thực tế.
- **Theo dõi & Đếm người bằng ByteTrack**: Kết hợp cấu hình tracker tùy chỉnh (`custom_bytetrack.yaml`) với bộ đệm theo dõi lớn để tránh đứt gãy hoặc nhảy ID khi đối tượng bị che khuất tạm thời.
- **Vạch đếm đường chéo (Diagonal Line)**: Sử dụng tích chéo toán học (Cross Product) để xác định chính xác chiều di chuyển xuyên qua vạch (A -> B hoặc B -> A).
- **Trực quan hóa sinh động (Live Visualization)**: Bounding boxes tự động đổi màu khi đối tượng đứng ở hai phía khác nhau của vạch (Xanh lá Neon vs Hồng/Tím Neon) và vạch đếm lóe sáng khi có người đi qua.
- **Hỗ trợ Headless Server**: Tự động phát hiện môi trường đồ họa để chạy trực tiếp trên cửa sổ GUI hoặc tự động xuất video thành phẩm (`.avi`) trên máy chủ không có màn hình (SSH/Docker).

---

## 📁 Cấu Trúc Thư Mục Dự Án

```text
Head-Counting-System-YOLOv26-ByteTrack/
├── configs/                # Các file cấu hình YAML cho dataset và tracker
│   ├── data_stage1.yaml    # Cấu hình dataset giai đoạn 1 (External Dataset)
│   ├── data_stage2.yaml    # Cấu hình dataset giai đoạn 2 (Custom/Local Dataset)
│   └── custom_bytetrack.yaml # Tham số tối ưu cho thuật toán ByteTrack
├── data/                   # Dữ liệu hình ảnh và nhãn (được bỏ qua bởi git)
│   ├── raw_videos/         # Nguồn video thô và file nhãn gốc (.top)
│   ├── external_dataset/   # Tập dữ liệu ảnh/nhãn dùng cho Stage 1
│   └── custom_dataset/     # Tập dữ liệu trích xuất dùng cho Stage 2 Fine-Tuning
├── models/                 # Lưu trữ trọng số mô hình đã huấn luyện (.pt)
│   ├── stage1/             # Kết quả train của Stage 1 (best.pt, last.pt)
│   ├── stage2/             # Kết quả fine-tune hoàn chỉnh nhất (best.pt)
│   └── pretrained/         # Thư mục chứa trọng số tiền huấn luyện (Pretrained weights)
│       └── yolov8n.pt
├── outputs/                # Kết quả đầu ra (video demo, kiểm tra nhãn)
├── src/                    # Mã nguồn xử lý dự án
│   ├── data_prep/          # Tiền xử lý dữ liệu
│   │   ├── prepare_label.py # Trích xuất video thô & chuyển nhãn gốc sang định dạng Labelme
│   │   ├── json2yolo.py    # Chuyển đổi định dạng Labelme sang nhãn YOLO & chia Train/Val
│   │   └── check_data_quality.py # Công cụ trực quan và kiểm tra chất lượng nhãn
│   ├── train/              # Huấn luyện mô hình
│   │   ├── train_stage1.py  # Huấn luyện giai đoạn 1
│   │   └── train_stage2.py  # Tinh chỉnh (fine-tune) giai đoạn 2
│   ├── test/               # Kiểm tra mô hình
│   │   ├── test_stage1.py
│   │   └── test_stage2.py
│   └── inference/          # Ứng dụng thực tế
│       └── count_people.py  # Trực tiếp chạy tracking & đếm người từ video test
└── requirements.txt        # Các thư viện Python cần thiết
```

---

## 🛠️ Hướng Dẫn Cài Đặt & Build Dự Án

### 1. Chuẩn bị môi trường
Dự án được khuyến nghị chạy trên hệ điều hành Linux (Ubuntu) với GPU NVIDIA để đảm bảo hiệu suất tốt nhất.

Tạo môi trường ảo Python và kích hoạt:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Cài đặt các thư viện phụ thuộc
Cài đặt toàn bộ các thư viện được liệt kê trong file `requirements.txt`:
```bash
pip install -r requirements.txt
```
> [!NOTE]  
> Thư viện `lapx` là thành phần bắt buộc để thuật toán ByteTrack thực hiện ánh xạ ma trận khoảng cách hiệu quả.

---

## 🔄 Quy Trình Xử Lý & Huấn Luyện Mô Hình

### Bước 1: Chuẩn bị dữ liệu cục bộ
Đặt video mẫu `video_train_3p30s.mp4` và file nhãn định vị đầu người `TownCentre-groundtruth.top` vào thư mục `data/raw_videos/`.

Chạy lệnh trích xuất khung hình và chuyển đổi sang nhãn bán cấu trúc (Labelme JSON):
```bash
python src/data_prep/prepare_label.py
```
*Kết quả sẽ được lưu tạm tại `data/custom_dataset/labelme_workspace/`.*

### Bước 2: Chuyển đổi sang định dạng YOLO & Chia tập dữ liệu
Chạy script để tự động chuẩn hóa tọa độ hộp nhãn về dạng tỷ lệ `[0-1]` của YOLO và chia tập dữ liệu theo tỷ lệ 80% Train / 20% Validation:
```bash
python src/data_prep/json2yolo.py
```

### Bước 3: Kiểm tra chất lượng dữ liệu nhãn (Tùy chọn)
Chạy script kiểm tra chất lượng để vẽ thử bounding box lên ảnh ngẫu nhiên, giúp bạn rà soát lại xem nhãn có bị lệch hay không:
```bash
python src/data_prep/check_data_quality.py
```
*Hãy mở và kiểm tra các ảnh mẫu sinh ra trong thư mục `outputs/data_check/`.*

### Bước 4: Huấn luyện Giai đoạn 1 (Stage 1)
Huấn luyện mô hình YOLO cơ sở trên tập dữ liệu ngoại cảnh rộng lớn:
```bash
python src/train/train_stage1.py
```
*Trọng số tốt nhất sau khi kết thúc sẽ nằm tại `models/stage1/weights/best.pt`.*

### Bước 5: Fine-Tuning Giai đoạn 2 (Stage 2)
Tải bộ não của Giai đoạn 1 và tinh chỉnh trên tập dữ liệu video cục bộ của bạn bằng cách đóng băng một số lớp đầu tiên và giảm tốc độ học:
```bash
python src/train/train_stage2.py
```
*Trọng số tối ưu sau cùng sẽ được lưu tại `models/stage2/weights/best.pt`.*

---

## 🏃‍♂️ Chạy Demo Đếm Người & Theo Dõi

Đảm bảo bạn đã có file video test đặt tại `data/raw_videos/video_test_1p30s.mp4`. Tiến hành chạy ứng dụng chính:
```bash
python src/inference/count_people.py
```

- **Nếu máy tính có màn hình (hoặc cắm HDMI)**: Hệ thống sẽ tự động hiển thị một cửa sổ video trực quan tiến độ xử lý thời gian thực. Bấm phím `q` trên màn hình hiển thị để dừng chương trình sớm.
- **Nếu chạy headless (qua SSH/Terminal không có đồ họa)**: Hệ thống tự động bỏ qua việc hiển thị GUI để tối ưu hóa tài nguyên và tiến hành lưu kết xuất thẳng thành file video thành phẩm.
- **Đầu ra**: Video kết quả có vẽ sẵn vạch đếm, bounding box đổi màu và thông số thời gian thực sẽ được lưu vào: `outputs/counted_video.avi`.

---

## ⚡ Mẹo Tối Ưu Hóa & Xử Lý Quá Tải GPU

Khi huấn luyện mô hình sâu, GPU (như RTX 3070 Ti) dễ gặp tình trạng quá nhiệt hoặc đơ hệ thống do chạy hết công suất. Bạn có thể xử lý theo các cách dưới đây:

### Giới hạn công suất tiêu thụ của GPU (Khuyên dùng)
Bạn có thể giới hạn điện năng (Power Limit) của card đồ họa bằng `nvidia-smi` để GPU chạy mát hơn (chỉ giảm khoảng 5-10% tốc độ huấn luyện nhưng giảm nhiệt độ rõ rệt):
```bash
sudo nvidia-smi -pm 1       # Bật chế độ persistence mode
sudo nvidia-smi -pl 150     # Giới hạn điện năng tối đa ở mức 150W (hoặc tùy thuộc card của bạn)
```

### Giảm tải tham số trong mã nguồn
Nếu gặp lỗi `CUDA out of memory`, hãy mở file huấn luyện và chỉnh sửa giảm các tham số:
- Giảm `batch=8` hoặc `batch=4` (mặc định trong code đang để 16).
- Giảm `workers=2` hoặc `workers=4`.
- Chỉnh lại kích thước ảnh huấn luyện `imgsz=416` (thay vì 640).
