STEP 12 - BO SUNG 4 VIDEO VUON DUA BEN TRE (KHONG AUGMENTATION)
=============================================================

MUC TIEU
- Lay 4 video moi: data/data_bo_sung/*.mp4 (hoac .mov/.avi/.mkv)
- Trich frame, kiem tra trung va chat luong.
- Model YOLOv8s 1-class DE XUAT bbox, CON NGUOI kiem tra.
- Tao bbox YOLO cho Detection 1 class va crop vuong 1080x1080 cho Classification.
- ResNet101 DE XUAT class; CON NGUOI xac nhan 3 class.
- Bo sung vao dataset V4 (Detection) va V2 (Classification) neu da kiem tra.
- Khong augmentation them. Khong thay doi B8 V3, B11 V1 hay video goc.

I. CAI DAT

1. Giai nen ZIP ngay trong C:\coconut_do_an de co:
   scripts/data_supplement/step12_supplement_video.py
   scripts/data_supplement/__init__.py

2. Dat 4 video vao:
   C:\coconut_do_an\data\data_bo_sung\
   CHI dat 4 video goc vao root nay; khong doi ten khi da chay prepare.

3. Mo PowerShell trong C:\coconut_do_an, kich hoat .venv.
   Neu thieu thu vien, chi cai thu vien thieu:
   python -m pip install opencv-python pillow numpy matplotlib pyyaml ultralytics torch torchvision

II. CHAY THEO THU TU

1) Trich frame va loc trung trong cung video:
   python -m scripts.data_supplement.step12_supplement_video prepare --interval 3

   Co the tang --interval 5 de lay it frame hon. Phai chot truoc lan chay dau.
   Kiem tra:
   data/data_bo_sung/step12_work/frame_manifest.csv
   reports/data_processing/12_video_supplement/figures/01_extracted_frames.png
   reports/data_processing/12_video_supplement/figures/01_rejected_duplicate_examples.png

2) YOLOv8s de xuat bbox 1 class:
   python -m scripts.data_supplement.step12_supplement_video detect --weights models/detection/yolov8s_best.pt

   BBOX LA DE XUAT, chua phai ground truth. Weights phai la model 1 class.

3) Review tat ca bbox bang chuot:
   python -m scripts.data_supplement.step12_supplement_video review-det

   Phim / chuot:
   - Keo CHUOT TRAI: them bbox bi sot
   - CHUOT PHAI trong bbox: xoa bbox sai
   - S: luu frame va bbox da duyet (co the 0 bbox neu anh negative)
   - X: bo frame
   - U: undo
   - R: khoi phuc de xuat ban dau
   - Q: tam dung, chay lai lenh de tiep tuc

   File bao cao:
   data/data_bo_sung/step12_work/detection_review.csv
   data/data_bo_sung/step12_work/bbox_changes.csv

4) Crop 1:1, 20% context, padding neu cham bien, resize 1080x1080.
   Dung ResNet101 de xuat class (neu file checkpoint tuong thich):
   python -m scripts.data_supplement.step12_supplement_video crop-classify --cls-weights models/classification/resnet101best.pth

   Neu checkpoint khong phai ResNet101 state_dict 3 class hoac mapping khong ro,
   KHONG CO gan doc file weights bang cach bo qua kiem tra. Dung che do thu cong:
   python -m scripts.data_supplement.step12_supplement_video crop-classify

   Chu y: model ResNet101 mac dinh size 224 va ImageNet normalization;
   PHAI doi chieu cau hinh training cua model truoc khi tin confidence.
   Mapping mac dinh ImageFolder: 0 flower, 1 mature, 2 young.

5) Review nhan Classification thu cong (bat buoc, du co model AI):
   python -m scripts.data_supplement.step12_supplement_video review-cls

   Phim:
   - 1: coconut_flower
   - 2: mature_coconut
   - 3: young_coconut
   - S: xac nhan class do AI de xuat (neu co)
   - B: loai vi qua mo
   - C: loai vi crop sai
   - W: loai vi sai doi tuong
   - U: loai vi khong nhan dang duoc
   - X: loai nhung chua ro ly do
   - Q: tam dung; chay lai de tiep tuc

6) Chia video: mo bang CSV sau, dien 2 cot group_id va split.
   data/data_bo_sung/step12_work/video_assignments.csv

   group_id = ma CAY/BONG; neu nhieu video cung cay, ghi CUNG group_id.
   split chi duoc: train | val | test
   KHONG chia cac frame cung video/cung cay vao nhieu split!
   Neu cay da co anh trong TRAIN cu, video moi cung cay KHONG duoc vao VAL/TEST.
   Neu muon test doc lap, khong cho video do vao TRAIN cua bat ky model nao.

7) KIEM TRA KHONG TAO DATASET:
   python -m scripts.data_supplement.step12_supplement_video finalize --dry-run

   Doc:
   reports/data_processing/12_video_supplement/before_after.csv
   reports/data_processing/12_video_supplement/cross_split_near_duplicates.csv
   reports/data_processing/12_video_supplement/figures/06_detection_before_after.png
   reports/data_processing/12_video_supplement/figures/06_classification_added_by_class.png

   Neu co near-duplicate qua cac split, code se TAO file:
   reports/data_processing/12_video_supplement/cross_split_review_decisions.csv
   Chi dien FALSE_POSITIVE va reason (ly do) neu thuc su khac doi tuong.
   Neu trung that, phai doi split / loai anh va chay lai dry-run.

8) Neu CSV+PNG dung va da xu ly cac canh bao, APPLY:
   python -m scripts.data_supplement.step12_supplement_video finalize --apply

III. CAC DATASET DUOC TAO

Detection CHI DATA BO SUNG:
 data/detection/processed/dataset_supplement_v1/

Detection V4 = B8 V3 + data bo sung (KHONG ghi de B8):
 data/detection/processed/dataset_split_one_class_v4/

Classification CHI DATA BO SUNG:
 data/classification/processed/dataset_supplement_v1/

Classification V2 = B11 V1 + data bo sung (KHONG ghi de B11):
 data/classification/processed/dataset_classification_augmented_v2/

DETECT: train/images, train/labels, val/images, val/labels, test/...
CLASSIFICATION: train/coconut_flower, train/mature_coconut, train/young_coconut, ...

IV. BANG CHUNG CHO BAO CAO

reports/data_processing/12_video_supplement/
  HOW_TO_REVIEW_STEP12.txt
  pipeline_events.jsonl
  01_prepare_summary.json
  02_detection_summary.json
  03_review_summary.json
  04_crop_summary.json
  05_classification_review_summary.json
  06_final_summary.json
  07_export_validation.json (sau APPLY)
  before_after.csv
  cross_split_near_duplicates.csv
  cross_split_review_decisions.csv (neu co flags)
  figures/00_step12_workflow.png
  figures/01_extracted_frames.png
  figures/01_frames_by_video.png
  figures/01_rejected_duplicate_examples.png (neu co)
  figures/02_detection_proposals.png
  figures/03_reviewed_bboxes.png
  figures/04_crop_examples.png
  figures/05_review_class_counts.png
  figures/05_removed_crop_examples.png (neu co)
  figures/06_detection_before_after.png
  figures/06_classification_added_by_class.png

Quan trong: file .COMPLETE o ca 4 output cho biet da copy+kiem tra dem thanh cong.
Neu thay .INCOMPLETE => TUYET DOI KHONG DUNG DE TRAIN / DANH GIA.

V. LUU Y KHOA HOC

4 video/4 bong KHONG tu dong tuong duong 4 mau doc lap neu cung cay.
Phat hien trung pHash chi tao CANH BAO, phai kiem tra bang mat.
Model auto-label co the sai; phai REVIEW lai toan bo.
Anh crop 1080x1080 co the chua them chi tiet that tu anh goc nho.
Neu val/test thay doi, bao cao so lieu va ket qua danh gia moi tach biet ket qua cu.
Khong co phep augment moi nao trong Step 12.
