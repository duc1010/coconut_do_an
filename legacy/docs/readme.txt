HUONG DAN CHAY COCONUT PIPELINE V1 (BUOC 1-5)
Cap nhat: 27/10/2026 | Moi truong: Windows, PowerShell trong VSCode

======================================================================
0. TRANG THAI HIEN TAI
======================================================================
Da chay: Video UAV -> YOLOv8s -> DeepSORT -> Crop Collector ->
ResNet101 -> Voting theo Local Track ID.

CHUA LAM: Long-term Re-ID, Global ID, dem qua dua duy nhat,
uoc luong san luong va danh gia end-to-end.

39 hay 476 Local Track ID KHONG dong nghia 39 hay 476 qua dua duy nhat.
So anh crop cung KHONG phai so qua dua.

======================================================================
1. CHUAN BI TRONG VSCODE
======================================================================
Mo folder: C:\coconut_do_an
Mo Terminal -> PowerShell. Kiem tra dang o C:\coconut_do_an.

Kich hoat moi truong ao neu Terminal chua hien (.venv):
  .\.venv\Scripts\Activate.ps1

Kiem tra branch Git:
  git branch --show-current
  git status -sb

Mong doi: main. Khong tu y xoa file dang thay doi.

Kiem tra model va video:
  Test-Path .\models\detection\yolov8s_best.pt
  Test-Path .\models\classification\resnet101best.pth
  Test-Path .\data\videos\test_uav.mp4

Model .pt/.pth duoc luu tren may, Git bo qua; may khac phai tai
checkpoint dung ten va dung duong dan truoc khi chay.

======================================================================
2. LENH NHANH NHAT: CHAY 4 MODULE BANG 1 LENH
======================================================================
Dat video moi vao data/videos/, vi du: video_moi.mp4

Xu ly TOAN BO video (0 = toan bo frame):
  python -m scripts.pipeline.run_v1 --video data/videos/video_moi.mp4 --run-name video_moi_full

Xu ly thu 100 frame (khong ghi de lan chay full):
  python -m scripts.pipeline.run_v1 --video data/videos/video_moi.mp4 --max-frames 100 --batch-size 8 --run-name video_moi_test100

Xu ly thu 30 frame:
  python -m scripts.pipeline.run_v1 --video data/videos/test_uav.mp4 --max-frames 30 --run-name test_full_v1_30_lan2

Giai thich tham so:
  --video       : duong dan video goc.
  --max-frames  : gioi han frame; bo qua / 0 la toan bo video.
  --batch-size  : so anh crop dua vao ResNet101 moi batch (mac dinh 16).
  --run-name    : ten THU MUC ket qua rieng cho mot lan chay.

QUAN TRONG: run-name khong duoc trung thu muc da co. Script se
tu choi ghi de. Muon chay lai, dung ten moi (vd. video_moi_full_v2).
Neu mot lan chay bi loi giua chung, thu muc do co the chua output do dang.
Kiem tra nguyen nhan va dung run-name moi de chay lai.

======================================================================
3. CAC BUOC KHI CHAY QUA run_v1.py
======================================================================
[1/4] scripts.tracking.run_deepsort
  YOLOv8s phat hien dua; DeepSORT gan Local Track ID qua cac frame.
  Xuat tracking/result.mp4 (video bbox + ID), tracking/tracks.csv.
  predicted=True la bbox duoc tracker du doan khi khong match detection.

[2/4] scripts.pipeline.extract_track_crops
  Doc video GOC va tracks.csv de cat anh theo Track ID.
  Bo qua predicted rows / missed frames; mo rong crop background 20%
  (theo code Crop Collector da chinh); xuat crops/ va crop_index.csv.

[3/4] scripts.pipeline.classify_track_crops
  Doc crop; load models/classification/resnet101best.pth;
  Resize 224, normalize ImageNet; predict va xuat xac suat 3 lop.
  Thu tu nhan: 0=coconut_flower, 1=mature_coconut, 2=young_coconut.
  Xuat classification_predictions.csv.

[4/4] scripts.pipeline.vote_track_classes
  Tinh trung binh xac suat tren cac crop cua tung LOCAL Track ID.
  Mac dinh it nhat 3 crop moi danh dau confirmed.
  Xuat track_classification.csv, trong do co final_class va confidence.

======================================================================
4. CAU TRUC OUTPUT CUA MOI LAN CHAY
======================================================================
outputs/pipeline_v1/<run-name>/
  tracking/
    result.mp4
    tracks.csv
  crops/
    ID_00001/
    ID_00002/
    ...
    crop_index.csv
  classification_predictions.csv
  track_classification.csv

Mo video result.mp4 bang VLC neu preview VSCode bao loi codec.
Khong dung video da ve bbox de cat crop; phai dung video goc.

======================================================================
5. CAC LENH KIEM TRA / DEM KET QUA
======================================================================
Thay <run-name> bang ten lan chay thuc te, vd. video_moi_full.

Dem tong Local Track ID va xem voting:
  Import-Csv .\outputs\pipeline_v1\video_moi_full\track_classification.csv | Measure-Object

Dem theo tung nhan:
  Import-Csv .\outputs\pipeline_v1\video_moi_full\track_classification.csv | Group-Object final_class | Select-Object Name, Count

Dem track confirmed / insufficient_crops:
  Import-Csv .\outputs\pipeline_v1\video_moi_full\track_classification.csv | Group-Object status | Select-Object Name, Count

Xem 10 dong voting dau:
  Import-Csv .\outputs\pipeline_v1\video_moi_full\track_classification.csv | Select-Object -First 10 | Format-Table track_id,num_crops,final_class,confidence,status

Dem so crop da classification:
  Import-Csv .\outputs\pipeline_v1\video_moi_full\classification_predictions.csv | Measure-Object

Dem phan bo NHAN THEO CROP (khong phai so dua):
  Import-Csv .\outputs\pipeline_v1\video_moi_full\classification_predictions.csv | Group-Object predicted_class | Select-Object Name, Count

Xem cac file output:
  Get-ChildItem .\outputs\pipeline_v1\video_moi_full -Recurse -File | Select-Object FullName,Length

======================================================================
6. KHI CAN CHAY RIENG TUNG MODULE
======================================================================
Vi du su dung video test_uav.mp4 va thu muc ten manual_test_v1.
Phai dung duong dan output CHUA TON TAI.

1) Tracking (toan bo video):
  python -m scripts.tracking.run_deepsort --video data/videos/test_uav.mp4 --output-video outputs/pipeline_v1/manual_test_v1/tracking/result.mp4 --output-csv outputs/pipeline_v1/manual_test_v1/tracking/tracks.csv

2) Crop Collector (max-frames 0 = toan bo video):
  python -m scripts.pipeline.extract_track_crops --video data/videos/test_uav.mp4 --tracks outputs/pipeline_v1/manual_test_v1/tracking/tracks.csv --output outputs/pipeline_v1/manual_test_v1/crops --max-frames 0

3) ResNet101 batch classification:
  python -m scripts.pipeline.classify_track_crops --crops outputs/pipeline_v1/manual_test_v1/crops --output outputs/pipeline_v1/manual_test_v1/classification_predictions.csv --batch-size 16

4) Track-level voting:
  python -m scripts.pipeline.vote_track_classes --input outputs/pipeline_v1/manual_test_v1/classification_predictions.csv --output outputs/pipeline_v1/manual_test_v1/track_classification.csv

Neu CUDA out-of-memory, thu batch-size 8 hoac 4 voi RUN MOI.

======================================================================
7. GIT: KIEM TRA VA LUU CODE
======================================================================
  git status -sb
  git diff --stat

Can review truoc khi git add; KHONG su dung git add . mot cach vo y:
- Khong commit .pt, .pth, video, anh crop, CSV output, tai lieu rieng.
- Co the commit README .txt va cac file Python/YAML da kiem tra.
- Neu dang lam viec voi team tren main, fetch va kiem tra origin/main
  truoc khi push; giai quyet thay doi cua dong doi neu co.

======================================================================
8. LOI THUONG GAP
======================================================================
ModuleNotFoundError: No module named 'scripts.pipeline'
  -> Kiem tra file scripts/pipeline/... co ton tai, chay tu root repo.

FileExistsError: output already exists
  -> Co che bao ve file cu; chon --run-name moi, khong ghi de.

Khong tim thay YOLO/ResNet checkpoint
  -> Kiem tra models/detection/yolov8s_best.pt va
     models/classification/resnet101best.pth.

No module named 'deep_sort_realtime'
  -> Kiem tra .venv va requirements.txt; cai dependencies vao dung .venv.

VSCode khong preview duoc result.mp4
  -> Mo bang VLC; dung ket luan video bi hong khi chua kiem tra.

======================================================================
9. VIEC CAN LAM TIEP
======================================================================
B6: Long-term Re-ID (gop cac Local Track ID cua CUNG mot trai dua).
B7: Global ID -> dem qua dua duy nhat theo nhan -> danh gia.

Khong the lay 476 Local Track ID trong video_moi lam 476 qua dua.
Phai xay dung va danh gia Re-ID, kiem tra sai so dem truoc khi
dua ra ket qua san luong/so qua chinh thuc.

Luu y: Khong co buoc Re-ID va dem duy nhat trong run_v1.py hien tai.
