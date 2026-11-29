# B4 — Data Cleaning (3 lớp dừa) theo quyết định của người gán nhãn

## Cách dùng trên PowerShell

1. Giải nén **nội dung** file ZIP vào `C:\coconut_do_an\` (thư mục gốc dự án), giữ đúng đường dẫn `scripts\detection\step04_clean_reviewed_raw.py` và `b3_review_results\...csv`.
2. Kiểm tra đang ở `(.venv) PS C:\coconut_do_an>` rồi chạy bản xem trước:

```powershell
python -m scripts.detection.step04_clean_reviewed_raw --dry-run
```

3. Mở thư mục `reports\data_processing\04_cleaning_preview_<timestamp>\`, đọc `summary.json`, `class_before_after.csv`, `bbox_changes.csv`, `duplicate_decisions.csv` và các ảnh trong `figures`.
4. Nếu đúng, chạy tạo tập sạch:

```powershell
python -m scripts.detection.step04_clean_reviewed_raw --apply
```

## Quy tắc B4

| Tình huống | Hành động | File giải trình |
|---|---|---|
| 59 bbox vượt biên rất nhỏ | Clip vào `[0,1]` | `bbox_changes.csv` |
| 2 bbox có kích thước bằng 0, 2 polygon được chọn bỏ tại B3 | Bỏ **dòng annotation** | `bbox_changes.csv` |
| 2 bbox nghi sai (ảnh 126 dòng 8; ảnh 383 dòng 16) | Bỏ **dòng annotation** | `bbox_changes.csv` |
| Bbox `dua_can_thu_hoach` quá nhỏ | Bỏ nếu diện tích chuẩn hóa dưới 0.0001 **HOẶC** cạnh ngắn dưới 10 pixel | `bbox_changes.csv` |
| Bbox hoa dừa lớn/cận cảnh | Giữ nguyên | `review_case_dispositions.csv` |
| 58 cờ chất lượng đã review | Giữ ảnh, trừ khi ảnh bị loại bởi tiêu chí trùng | `review_case_dispositions.csv` |
| 29 cặp gần trùng/24 nhóm | So sánh độ phân giải, độ nét, độ sáng và nhãn; giữ bản đo được tốt hơn. Nếu class/bbox khác nhau hoặc ảnh quá khác thì **giữ cả hai** | `duplicate_decisions.csv` |
| Ảnh không còn bbox hợp lệ | Loại ảnh cùng label khỏi **tập sạch** để tránh dạy model rằng quả dừa là nền | `image_manifest.csv` |

**Đây là các ngưỡng bảo thủ được lựa chọn cho B4, không phải một chuẩn duy nhất.** Bạn có thể chỉnh và chạy lại vào thư mục đầu ra mới:

```powershell
python -m scripts.detection.step04_clean_reviewed_raw --apply `
  --harvest-small-area 0.0001 `
  --harvest-small-min-side 10 `
  --output data/detection/processed/data_clean_v2
```

## Dữ liệu và báo cáo sẽ nằm ở đâu?

- **Không sửa/xóa** `data\detection\raw\images`, `raw\labels`.
- Tập sạch: `data\detection\processed\data_clean\images`, `labels`, `data.yaml`.
- Nhật ký B4, PNG trước/sau, CSV từng trường hợp: `reports\data_processing\04_cleaning_<timestamp>\`.
- `review_case_dispositions.csv` theo dõi **toàn bộ 182 ca từ B3**, kể cả trường hợp được giữ.
- `image_manifest.csv` kèm checksum SHA-256 từng ảnh và label gốc.
- `bbox_changes.csv` có **từng dòng trước/sau** và lý do sửa/xóa.
- `duplicate_decisions.csv` có điểm chất lượng và ảnh được giữ trong mỗi nhóm.
- `figures/modified_annotations`: toàn bộ các ảnh có nhãn được thay đổi (trước/sau).
- `figures/duplicate_comparisons`: ảnh bị loại và ảnh được giữ đặt cạnh nhau.
- `figures/summary_before_after.png` và `class_before_after.csv`: tổng hợp số lượng ảnh và bbox theo 3 class.

`data.yaml` được giữ lại để bảo toàn ánh xạ class. Sau B4 cần B5 chia Train/Val/Test theo **nhóm ảnh liên quan**, sau đó tạo `data.yaml` huấn luyện với đường dẫn split mới. **Chưa sử dụng tập sạch chưa chia để huấn luyện/đánh giá.**

## Giới hạn kiểm chứng

Trợ lý không truy cập trực tiếp vào thư mục `C:\coconut_do_an` của bạn. Script được thử nghiệm bằng dữ liệu YOLO giả lập và tự kiểm chứng số lượng + ảnh/nhãn sau khi ghi; **số lượng thực tế sau B4 chỉ có thể báo khi bạn chạy trên 1.214 ảnh RAW**. Không có lời khẳng định đã xóa ảnh RAW.

Nếu gặp `FileExistsError` vì `processed\data_clean` đã có dữ liệu: **không xóa bừa**. Chọn một tên mới qua `--output` để giữ kết quả cũ.
