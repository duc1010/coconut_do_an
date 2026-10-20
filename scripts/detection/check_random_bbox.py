import os
import cv2
import random

# =========================
# CONFIG
# =========================
IMAGE_DIR = r"C:\coconut_do_an\data\detection\processed\images\train"
LABEL_DIR = r"C:\coconut_do_an\data\detection\processed\labels\train"
OUTPUT_DIR = r"C:\coconut_do_an\outputs\bbox_check"

NUM_SAMPLES = 200

# Nếu detection hiện tại chỉ có 1 class:
CLASS_NAMES = ["coconut"]

# Nếu đang có 4 class thì thay bằng:
# CLASS_NAMES = [
#     "hoa_dua",
#     "dua_2_3_thang",
#     "dua_4_5_thang",
#     "dua_6_thang"
# ]


# =========================
# CREATE OUTPUT FOLDER
# =========================
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================
# GET IMAGE LIST
# =========================
valid_exts = [".jpg", ".jpeg", ".png", ".bmp"]

image_files = [
    f for f in os.listdir(IMAGE_DIR)
    if os.path.splitext(f)[1].lower() in valid_exts
]

print(f"Tổng số ảnh train: {len(image_files)}")

if len(image_files) == 0:
    raise RuntimeError("Không tìm thấy ảnh trong IMAGE_DIR")

sample_size = min(NUM_SAMPLES, len(image_files))

random.seed(42)
selected_images = random.sample(image_files, sample_size)

print(f"Đã chọn ngẫu nhiên {sample_size} ảnh")


# =========================
# DRAW BBOX
# =========================
for idx, image_name in enumerate(selected_images, start=1):

    image_path = os.path.join(IMAGE_DIR, image_name)

    label_name = os.path.splitext(image_name)[0] + ".txt"
    label_path = os.path.join(LABEL_DIR, label_name)

    image = cv2.imread(image_path)

    if image is None:
        print(f"[ERROR] Không đọc được ảnh: {image_name}")
        continue

    h, w = image.shape[:2]

    # Nếu có file label
    if os.path.exists(label_path):

        with open(label_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        for line in lines:

            line = line.strip()

            if not line:
                continue

            parts = line.split()

            if len(parts) < 5:
                print(f"[WARNING] Label sai format: {label_path}")
                continue

            class_id = int(float(parts[0]))
            x_center = float(parts[1])
            y_center = float(parts[2])
            bbox_width = float(parts[3])
            bbox_height = float(parts[4])

            # YOLO normalized -> pixel
            x_center *= w
            y_center *= h
            bbox_width *= w
            bbox_height *= h

            x1 = int(x_center - bbox_width / 2)
            y1 = int(y_center - bbox_height / 2)

            x2 = int(x_center + bbox_width / 2)
            y2 = int(y_center + bbox_height / 2)

            # Giữ bbox trong ảnh
            x1 = max(0, x1)
            y1 = max(0, y1)

            x2 = min(w - 1, x2)
            y2 = min(h - 1, y2)

            # Class name
            if 0 <= class_id < len(CLASS_NAMES):
                class_name = CLASS_NAMES[class_id]
            else:
                class_name = f"class_{class_id}"

            # Vẽ bbox
            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Hiện class
            cv2.putText(
                image,
                class_name,
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    else:
        # Đánh dấu nếu ảnh không có label
        cv2.putText(
            image,
            "NO LABEL",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        print(f"[WARNING] Không có label: {image_name}")

    # =========================
    # SAVE
    # =========================
    output_name = f"{idx:03d}_{image_name}"
    output_path = os.path.join(
        OUTPUT_DIR,
        output_name
    )

    cv2.imwrite(output_path, image)

    print(
        f"[{idx}/{sample_size}] Saved: {output_name}"
    )


print("\nDONE")
print(f"Ảnh kiểm tra nằm tại:")
print(OUTPUT_DIR)