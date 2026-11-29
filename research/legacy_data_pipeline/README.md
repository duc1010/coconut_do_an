# Coconut COCO data pipeline

This project merges two COCO object-detection datasets, copies their images, remaps image/annotation IDs, harmonizes the four class names, splits by image into Train/Val/Test, and optionally creates one-class COCO annotations. **Original four-class annotations are preserved** for flower-specific recall evaluation.

## 1. Prepare the folders

Put your original files here (rename only the annotation JSON file):

```
data/
  dataset_1/
    annotations.json
    images/  <-- all images referenced by dataset 1 JSON
  dataset_2/
    annotations.json
    images/  <-- all images referenced by dataset 2 JSON
```

Roboflow COCO exports sometimes put images next to `_annotations.coco.json` in `train/`. Move/copy those images into the `images/` folder above. Preserve image filenames exactly as they appear in JSON `images[].file_name`. If images are nested, keep the relative directory structure referenced by `file_name`.

**This ZIP intentionally does not include your original photos or annotation JSONs.** Add them yourself. There is no need to upload original images to ChatGPT.

## 2. Run (from project root)

```bash
python scripts/01_inspect.py
python scripts/02_merge.py
python scripts/03_split.py
python scripts/04_validate.py
python scripts/05_one_class.py
```

Use Python 3.9+. These commands also work in a Google Colab terminal after uploading/unzipping the project and adding your datasets.

## 3. Outputs

- `output/merged/images/` + `annotations_4class.json`: all images and 4-class COCO labels
- `output/split/{train,val,test}/images/`: disjoint image splits
- `output/split/{train,val,test}/annotations_4class.json`: original four-class labels
- `output/split/{train,val,test}/annotations_1class.json`: optional one-class labels for detection

## 4. Important notes

- This project **does not train** Faster R-CNN or YOLO. It prepares COCO labels usable for Faster R-CNN; YOLO needs a separate COCO-to-YOLO conversion.
- The split script uses a **greedy multi-label balancing heuristic**; it is not an exact stratification guarantee. Check class counts in every split, especially the rare `hoa_dua` class.
- `02_merge.py` reports invalid/out-of-bounds boxes but **does not silently delete or modify them**. Review the warnings and fix source annotations before training.
- IDs are unique *within the merged dataset*; copied images are renamed to avoid filename collisions.
- Splitting by image prevents exact image overlap but does **not** prevent leakage from near-duplicate photos or augmented variants. Group those before splitting if present.
- Split before doing augmentation; apply augmentation to Train only.
- The class `coco-phat-trien` is ignored only if it has no labeled annotations. Unknown annotated classes raise an error.
