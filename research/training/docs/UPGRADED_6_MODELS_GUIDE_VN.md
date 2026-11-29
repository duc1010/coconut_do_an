# Nâng cấp 6 mô hình, 100 epoch, đúng thư mục src/

**Từ source gốc người dùng cung cấp:** `src.zip`, `train_det.py`, `train_cls.py`.

## Quy tắc dữ liệu
- Detection: `data/detection/processed/dataset_split_one_class_v4` với `train/images`, `train/labels`, `val`, `test`, **1 class**.
- Classification: `data/classification/processed/dataset_classification_augmented_v2`, `train/val/test/{coconut_flower,mature_coconut,young_coconut}`, **3 class**.
- Không chỉnh sửa/resize ảnh nguồn trong `data/`. Classification dùng nguyên crop 1080×1080, `image_size: null` (không có Resize).
- Detection: **full-scene letterbox 1080×1080**, resize đồng tỷ lệ + padding, không chia tile/crop và không kéo giãn ảnh. Chỉ tạo cache PNG trong `runs/`, không sửa dataset `data/`.
- Validation/TEST Detection trên đúng full-scene 1080 letterbox và bbox đã biến đổi tương ứng. Xem `docs/INPUT_1080_NO_DISTORTION.md`.
- Baseline cũ có kích thước 224/768 và quy trình khác. Không đánh đồng kết quả baseline với thí nghiệm full-scene 1080 mới.

## Bảng kiến trúc dùng cho báo cáo
| Model | Đặc trưng gốc | Module đề xuất | Vị trí | Nhãn |
| --- | --- | --- | --- | --- |
| YOLOv5s | Conv, C3/CSP, SPPF, PAN, Detect | C3ECA | hai block C3, backbone index 4 và 6 | 1 coconut_object |
| YOLOv8s | Conv, C2f, SPPF, PAN/FPN, Detect | ECA | ngay sau C2f module index 15 (P3, 128 channels theo checkpoint đã inspect) | 1 coconut_object |
| Faster R-CNN | ResNet50, FPN, RPN, RoI Align, FastRCNN Head | CBAM | feature maps FPN keys 0,1,2,3; 256 channels | foreground=1; background=0 |
| MobileNetV2 | Conv + Inverted Residual + depthwise + pointwise | ECA | sau features[18] trước global pooling, 1280 channels | 3 classes |
| ResNet50 | Conv1, layer1[3], layer2[4], layer3[6], layer4[3], avgpool, FC | CBAM | sau layer3, 1024 channels | 3 classes |
| ResNet101 | Conv1, layer1[3], layer2[4], layer3[23], layer4[3], avgpool, FC | ECA | sau layer3, 1024 channels | 3 classes |

Đây là 6 **mô hình cải tiến proposed**, không phải baseline gốc. Chỉ kết luận vượt baseline nếu thực nghiệm đạt; các checkpoint baseline cũ giữ nguyên. `architecture.txt`, `architecture_layers.csv`, `architecture_summary.json` tại runs chứa thông số thực tế, không ghi số đo giả.

## Kiểm tra an toàn trước khi thuê GPU
Đứng tại root `C:\coconut_do_an` hoặc root repo trên Linux. Môi trường phải có torch+torchvision phù hợp, Ultralytics, YOLOv5 v7.0 (vendored `third_party/yolov5`), torchmetrics, pycocotools, PIL, sklearn và yaml.

```powershell
python -m src.coconut_det.models.yolov5_eca --check
# Nếu chưa cài C3ECA, chạy --apply tạo backup như hướng dẫn bên dưới.
python train_cls.py --config configs/classification/proposed_attention_v2_100ep.yaml --preflight
python train_det.py --config configs/detection/proposed_attention_v4_100ep.yaml --preflight
python -c "from src.coconut_det.training.yolo_attention import smoke_yolov8_graph; print(smoke_yolov8_graph())"
```

Các lệnh này **không train**. Lệnh kiểm tra YOLOv8 graph có thể cần cài Ultralytics. `--check` YOLOv5 không sửa file.

## YOLOv5 - bước sửa source có chủ ý, không tự động
YOLOv5 v7.0 parser chỉ hiểu những module đã đăng ký trong `third_party/yolov5/models/`.
Để model **C3ECA thực sự train được**, phải cập nhật repo vendored và giữ bản backup. Chỉ làm khi đã kiểm tra đúng v7.0 và đang ở branch thí nghiệm:

```powershell
python -m src.coconut_det.models.yolov5_eca --repo third_party/yolov5 --apply
```

Lệnh tạo `common.py.before_coconut_eca`, `yolo.py.before_coconut_eca` ngay cạnh file trước khi chỉnh. Nếu đang có nhiều dự án phụ thuộc vào `third_party/yolov5`, cân nhắc tạo bản clone sạch riêng. Không chỉnh checkpoint baseline.

## Train đủ 100 epoch (không early stopping)
```powershell
python train_cls.py --config configs/classification/proposed_attention_v2_100ep.yaml
python train_det.py --config configs/detection/proposed_attention_v4_100ep.yaml
```

Mỗi mô hình là một lượt train với transfer learning từ trọng số ImageNet/COCO/YOLO chính thức, tối ưu các weight (fine-tuning). **Không phải random initialization**, không phải tiếp tục từ model dừa cũ. Training không tự tải dataset nguồn; Detection tạo cache **full-scene 1080 letterbox** trong `runs/`, không sửa dữ liệu gốc.

## Khi bị ngắt train
Chỉnh đúng YAML đang chạy: `checkpoint.resume: true` (Classification) hoặc `training.resume: true` (Detection). KHÔNG đổi `project.name` khi resume. Classifier checkpoint lưu optimizer, scheduler và AMP scaler.

## Output
`runs/classification/proposed_attention_v2_100ep_01/<model>/` và `runs/detection/proposed_attention_v4_100ep_01/<model>/`.
Source cũ, checkpoint cũ, pipeline V3 và TEST split không bị chỉnh. Phần TEST chỉ đánh giá sau khi chọn best theo VAL (train_cls/test_det hiện có của source).

## Lưu ý trước khi thanh toán GPU
- **Chưa kiểm thử train 100 epoch trên GPU thuê** trong môi trường này.
- Graph YOLO tùy thuộc phiên bản Ultralytics/YOLOv5 v7.0. Smoke-test graph trước để phát hiện API thay đổi.
- Check `torch.cuda.is_available()`, GPU VRAM, dung lượng checkpoint, class label và config YOLO YAML trước khi train.
- Nếu báo OOM, chỉ thay batch và **ghi lại giá trị** trong báo cáo, không tự thay image_size/augmentation.
- Để so sánh attention công bằng, baseline cũng phải train cùng chế độ full-scene-letterbox/1080/seed/hyperparams. Bản vá native hiện chỉ cho phép `architecture.variant: proposed` và từ chối baseline để tránh resize âm thầm.
- So sánh Precision/Recall/mAP50–95/F1, macro-F1 từng lớp, tốc độ và lỗi đếm trên video; không kết luận cải tiến dựa vào accuracy tổng.
