# COCONUT – PIPELINE TỰ ĐỘNG CHO VIDEO UAV MỚI (V3.1)

**Mục tiêu:** Chỉ cung cấp **MP4 gốc**. Hệ thống tự chạy Detection YOLOv8s → DeepSORT → lấy mẫu crop đúng frame → ResNet101 Classification → Global Re-ID tự động (similarity ≥ 0.90) → Voting theo Global ID → xuất số dừa và sản lượng *dự kiến theo quy tắc*.

**Không sử dụng** `tracks.csv`, 35.111 crop hoặc 477 Track ID của video cũ. **Không yêu cầu review thủ công**. Giữ nguyên dữ liệu gốc, script V1, model và mọi output V1/V2.

## 1. Cài đặt một lần trên branch riêng

Mở PowerShell ở `C:\coconut_do_an`, xác nhận `git branch --show-current` là `feature/global-reid-v2`.

Giải nén duy nhất `Coconut_Pipeline_Moi_One_Command_V3.zip` vào thư mục gốc dự án:

```powershell
Expand-Archive .\Coconut_Pipeline_Moi_One_Command_V3.zip -DestinationPath . -Force
```

Gói chứa **chỉ mã V3 và các thành phần Re-ID hỗ trợ**. Không ghi đè `run_v1.py`, `run_deepsort.py`, `classify_track_crops.py`, `vote_track_classes.py`, `extract_track_crops.py`, checkpoint model, dữ liệu hoặc kết quả trước đó.

Môi trường `.venv` vẫn cần những thư viện đang chạy thành công V1: PyTorch, ultralytics, OpenCV, numpy, Pillow, PyYAML và phụ thuộc DeepSORT. Code tái sử dụng checkpoint YOLO từ `configs/tracking/deepsort.yaml` và checkpoint Classification do `src/coconut_cls/inference.py` cấu hình.

Kiểm thử mã không cần checkpoint thật:

```powershell
python .\tests\test_one_command.py
```

> Đây là synthetic/mocked test. Bài test dùng YOLO/ResNet giả lập để kiểm tra luồng, crop, đánh số frame, ghép Re-ID và kết quả. Cần chạy video thật để xác minh mô hình thực tế.

## 2. Chạy VIDEO MỚI bằng MỘT lệnh

Chép MP4 gốc vào `data/videos/`, ví dụ `data/videos/cay_dua_05.mp4`.

```powershell
python -m scripts.pipeline.run_coconut_final --video "data/videos/cay_dua_05.mp4"
```

**ĐÚNG:** MP4 gốc, chưa vẽ bbox/ID. **SAI:** `outputs/**/tracking/result.mp4` (video đã được vẽ nhãn).

Lệnh tự sinh tên thư mục chạy theo thời gian dưới `outputs/pipeline_final/` để không ghi đè. Không cần đưa `--tracks` hoặc `--run-name`; không có giao diện review.

Nếu muốn tên thư mục cố định:

```powershell
python -m scripts.pipeline.run_coconut_final --video "data/videos/cay_dua_05.mp4" --run-name "cay_05"
```

## 3. Tăng/giảm chất lượng và tốc độ

Mặc định **8 crop đại diện theo thời gian / Local Track ID**. Ví dụ video cũ có 35.111 crop từ 477 Track ID; với cách này tối đa 3.816 crop cho số lượng ID đó (con số chỉ là ước lượng từ số ID cũ, không phải kết quả video mới). Nhờ vậy giảm đáng kể bước crop và Classification. Tracking YOLO vẫn phải đọc video gốc.

Muốn phân loại nhiều góc hơn:

```powershell
python -m scripts.pipeline.run_coconut_final --video "data/videos/cay_dua_05.mp4" --max-crops-per-track 12
```

Muốn chạy thử 100 frame:

```powershell
python -m scripts.pipeline.run_coconut_final --video "data/videos/cay_dua_05.mp4" --max-frames 100
```

Muốn xuất crop nhỏ hơn để tiết kiệm dung lượng, vẫn giữ phép crop B9 (vuông, 1.2x, padding):

```powershell
python -m scripts.pipeline.run_coconut_final --video "data/videos/cay_dua_05.mp4" --crop-size 640
```

Mặc định `--crop-size 1080` để tương thích quy cách xuất crop B9; ResNet101 vẫn dùng đầu vào `224` trong module Classification hiện có.

## 4. Kết quả cuối cùng ở đâu?

Ví dụ một lần chạy tên `cay_05`:

```text
outputs/pipeline_final/cay_05/
├── pipeline_settings.json          # video, tham số, provenance
├── tracking/
│   ├── tracks.csv                  # Local ID, bbox, frame
│   └── result.mp4                  # Video DeepSORT
├── crops/
│   ├── crop_index.csv
│   ├── crop_settings.json          # frame base=1, sampling
│   ├── sampled_tracks.csv          # trước/sau lấy mẫu theo ID
│   └── ID_00001/...
├── classification_predictions.csv # Xác suất 3 class
├── track_classification.csv       # Local voting (bằng chứng)
└── final_results/
    ├── KET_QUA_CUOI_CUNG.html      # MỞ FILE NÀY
    ├── yield_summary.csv           # Mature/young/flower & kỳ thu hoạch
    ├── yield_summary.json
    ├── global_inventory.csv        # 1 dòng = 1 Global ID
    ├── global_id_mapping.csv       # Local ID → Global ID
    ├── result_global_reid.mp4      # Overlay Global ID trên video gốc
    ├── duplicate_groups/           # nhóm đã gộp + 1 ảnh đại diện / nhóm
    ├── high_similarity_pairs/      # mọi cặp có similarity >= 0.90
    ├── uncertain_pairs/            # cặp >=0.90 nhưng bị chặn gộp
    ├── automatic_merges.csv        # vì sao gộp
    └── run_manifest.json
```

Trong PowerShell có thể mở file HTML bằng:

```powershell
Start-Process ".\outputs\pipeline_final\cay_05\final_results\KET_QUA_CUOI_CUNG.html"
```

Với tên thư mục tự sinh, Terminal cuối lệnh cũng in ra **đường dẫn thật**.

## 5. Nguyên tắc đếm và dự kiến thu hoạch

- **Dừa trưởng thành:** số Global ID lớp `mature_coconut` → lượng danh nghĩa **1–2 tháng**.
- **Dừa non:** số Global ID lớp `young_coconut` → lượng danh nghĩa **3–4 tháng**.
- **Hoa dừa / cụm hoa:** đếm riêng lớp `coconut_flower`, **chưa quy đổi** ra sản lượng **5–6 tháng**.
- **Chưa đủ tin cậy:** `uncertain_global_ids` đếm riêng, không tự cộng vào sản lượng chắc chắn.
- Cùng Local ID được đếm 1 lần, hai Local ID chỉ được gộp tự động nếu tương đồng và vượt qua các ràng buộc đồng xuất hiện / lịch sử lớp / complete-link.
- **0.90 là cosine similarity của đặc trưng màu/cạnh, không phải xác suất 90% cùng một trái.** Người dùng chấp nhận sai số; kết quả chưa được thẩm định ground truth vật thể.
- **Giả định 1–2 / 3–4 tháng chưa phải dự báo sinh học**, và có thể phụ thuộc giống, vụ, thời điểm quan sát, rụng trái, mục đích thu hoạch. Kết quả chỉ phản ánh đối tượng nhìn thấy trong video, không đảm bảo tổng số dừa khuất tán.

## 6. Nếu bị gián đoạn – không cần chạy lại bước đã thành công

Chỉ khi bạn đã đặt tên chạy cố định, ví dụ `--run-name "cay_05"`, chạy lại với **đúng các tham số** và thêm `--resume`:

```powershell
python -m scripts.pipeline.run_coconut_final --video "data/videos/cay_dua_05.mp4" --run-name "cay_05" --resume
```

Code kiểm tra marker của từng giai đoạn để tránh chạy lại các bước hoàn thành. Nếu công đoạn đang chạy bị ngắt giữa chừng, file xuất của công đoạn đó có thể chưa hoàn chỉnh; code **không tự xóa file** mà hướng dẫn bạn xử lý riêng, tránh mất dữ liệu.

## 7. Thông tin kỹ thuật / giới hạn

- Trong phần Tracking, giữ nguyên `scripts/tracking/run_deepsort.py` và YAML bạn đã dùng thành công.
- Trong Classification, giữ nguyên `scripts/pipeline/classify_track_crops.py` và `src/coconut_cls/inference.py`.
- Lấy mẫu 8 crop giúp tiết kiệm thời gian nhưng có thể bỏ sót một số góc nhìn; thử 12 hoặc 16 trên video quan trọng và so sánh.
- Re-ID hiện là heuristic HSV histogram + edge orientation, **không phải** embedding model đã học từ ground-truth trái dừa. Dùng để tạo baseline tự động, không mô tả là đã đạt độ chính xác Re-ID nhất định nếu chưa đánh giá đối chiếu số trái thực tế.
- Tracking/Classification có thể còn phát hiện sai/nhận nhầm; hai trái gần giống có thể bị gộp nhầm và cùng một trái có thể không được gộp. `uncertain_pairs` và `duplicate_groups` phục vụ kiểm chứng **sau khi chạy**, không yêu cầu người dùng xác nhận khi sử dụng.
- Một video nên tập trung vào **một cây** để số lượng và sản lượng hiển thị là của cây đó; nhiều cây trong một video cần phân đoạn theo cây trước.
- Nếu video không có Track ID xác nhận, hệ thống vẫn tạo kết quả 0 và ghi cảnh báo không thể kết luận cây không có trái.

**Tài liệu sử dụng:** chương III (15 paper) và chương IV của project; kết quả nội bộ cần được đánh giá trên video UAV có gán Global ID thực trước khi đưa ra kết luận về độ chính xác.
