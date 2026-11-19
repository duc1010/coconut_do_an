# Sáu mô hình dùng input 1080×1080 — không bóp méo hình dạng

## 1. Quy định

| Nhóm | Dataset cố định, KHÔNG ghi đè | Quy trình |
|---|---|---|
| Detection (YOLOv5s+ECA, YOLOv8s+ECA, Faster R-CNN+CBAM) | `data/detection/processed/dataset_split_one_class_v4` | **Một ảnh nguồn = một ảnh full-scene 1080×1080** bằng resize **đồng tỷ lệ** rồi **padding**; không chia tile, không crop toàn cảnh, không bóp méo tỷ lệ; bbox được biến đổi bằng đúng phép biến đổi ảnh |
| Classification (MobileNetV2+ECA, ResNet50+CBAM, ResNet101+ECA) | `data/classification/processed/dataset_classification_augmented_v2` | Crop vốn **1080×1080**, `image_size: null`, nạp trực tiếp, **không Resize** |
| Cả 6 mô hình | TRAIN/VAL/TEST nguyên split | 100 epoch, không dừng sớm, không ghi đè baseline |

**Lưu ý về từ ngữ:** Detection CÓ resize hình về tỷ lệ thích hợp để vừa hình vuông; chỉ **không bóp méo**. Không thể đồng thời yêu cầu mọi ảnh gốc có nhiều tỷ lệ khung hình trở thành 1080×1080, giữ toàn cảnh, mà không resize/padding. Khi ảnh dọc 3024×4032 sẽ được thu về 810×1080 rồi chèn viền 135 px hai bên. Ảnh ngang 1920×1080 được thu về 1080×608 và thêm viền 236 px trên/dưới. Ảnh gốc và nhãn gốc không đổi.

**YOLO stride=32**: `imgsz: 1080` thường được Ultralytics/YOLOv5 **làm tròn thành 1088** khi đưa vào mạng. Có thể có một lần nội suy đồng tỷ lệ 1080→1088 tại YOLO, **không bóp méo hình dạng**. Để input tensor thực tế luôn 1080 phải thay đổi cơ chế padding/stride của YOLO; patch này không giả vờ làm được việc đó. **Cỡ canvas dữ liệu chuẩn 1080, kích thước thực YOLO có thể 1088**. Torchvision Faster R-CNN có thể pad nội bộ đến kích thước chia hết cho 32 mà không thay đổi bbox hình học.

## 2. Cấu hình

`configs/classification/proposed_attention_v2_100ep.yaml`:
```yaml
data:
  root: data/classification/processed/dataset_classification_augmented_v2
  image_size: null
  expected_native_size: [1080, 1080]
  batch_size: 1
training:
  epochs: 100
  gradient_accumulation: 8
```

`configs/detection/proposed_attention_v4_100ep.yaml`:
```yaml
data:
  root: data/detection/processed/dataset_split_one_class_v4
  input_policy: letterbox_square_preserve_ratio
  image_size: 1080
training:
  epochs: 100
yolov5:
  batch_size: 2
yolov8:
  batch_size: 2
faster_rcnn:
  batch_size: 1
```

**Batch là cấu hình khởi điểm, KHÔNG có bảo đảm GPU cụ thể đủ VRAM.** Classification 1080 đặc biệt nặng, nhất là ResNet101; batch 1 vẫn có thể bị OOM. Thay batch/accumulation nếu cần và ghi lại trong báo cáo, đừng thay input lén. 1080 so với 224 có diện tích pixel đầu vào ~23.2 lần; 1088 so với 768 ~2.0 lần.

## 3. Cache và đánh giá

- Detection V4 gốc giữ nguyên, không sửa ảnh, nhãn, split.
- Code tạo **cache làm việc** PNG dưới `runs/detection/<project.name>/_letterbox_1080_cache/` với `train/images, train/labels`, `val/`, `test/`. **Mỗi ảnh gốc vẫn là một ảnh**, không nhân số mẫu do cắt tile.
- Nhãn YOLO được biến đổi từ tọa độ ảnh gốc sang đúng tọa độ trên canvas 1080. **Không crop/loại box do ranh giới tile**, vì không có tile.
- Test cuối cùng chạy trên canvas **full-scene 1080** của ảnh gốc TEST với nhãn đã chuyển đổi. Tính mAP ở cùng hệ tọa độ canvas cho cả 3 model. Các chỉ số này đo ở độ phân giải 1080 (không phải 4K nguyên pixel).
- Cache được ràng buộc với metadata tệp nguồn; khi nguồn thay đổi hoặc cache sai, chương trình từ chối sử dụng. Chọn tên thí nghiệm mới; không tự xóa dữ liệu gốc.
- Để chạy inference trên video mới, cần áp dụng **cùng letterbox + phép chuyển bbox ngược** trước Tracking/Re-ID; pipeline V3 cũ chưa được đổi trong patch này.

## 4. Áp dụng và kiểm tra (trên branch thí nghiệm)

Có hai trạng thái cài đặt khác nhau: (A) máy chỉ áp dụng patch 00–02 — dùng **bản 05_from_02** (đã bao gồm thay đổi 03–04), KHÔNG cài patch 03/04 nữa; (B) máy đã áp dụng cả 03–04 — dùng **bản 05_after_04**, KHÔNG cài bản 05_from_02. Đừng áp dụng cả hai.

Tại `C:\coconut_do_an`:
```powershell
git branch --show-current
git status --short
# kiểm tra đúng bản patch trước khi apply
git apply --check .\05_1080_all_models_from_02.patch
git apply .\05_1080_all_models_from_02.patch
```

Kiểm tra riêng code và dataset (không train):
```powershell
python -m pytest -q tests/test_letterbox_1080.py
python train_cls.py --config configs/classification/proposed_attention_v2_100ep.yaml --preflight
python -m src.coconut_det.models.yolov5_eca --repo third_party/yolov5 --check
python train_det.py --config configs/detection/proposed_attention_v4_100ep.yaml --preflight
```

Lưu ý Detection preflight cần YOLOv5 vendored đã được cập nhật `C3ECA` (lệnh `--apply` có backup) và thư viện `ultralytics` để khởi tạo graph YOLOv8s. Không khởi tạo cache/dataset trong các lệnh preflight. Đánh giá TEST chỉ nên chạy sau khi train và chọn checkpoint dựa vào VAL.

Lệnh train sau khi preflight + kiểm tra VRAM:
```powershell
python train_cls.py --config configs/classification/proposed_attention_v2_100ep.yaml
python train_det.py --config configs/detection/proposed_attention_v4_100ep.yaml
```

## 5. Mức kiểm chứng

Đã test trong môi trường có sẵn: letterbox giữ đúng dạng ngang/dọc, tọa độ bbox, cache nguồn bất biến, classification tensor 1080 không resize, biên dịch Python. **Chưa train 100 epoch, chưa kiểm chứng tải bộ nhớ thực tế trên GPU, chưa smoke đầy đủ YOLOv5/YOLOv8 trên thư viện cài ở máy bạn**. Việc YOLO làm tròn 1080→1088 cần quan sát log thực tế.
