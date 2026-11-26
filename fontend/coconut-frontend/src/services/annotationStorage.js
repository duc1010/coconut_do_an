const STORAGE_KEY = "coconut_ground_truth_v1";

// Retrieve saved annotations for a specific image.
export function getAnnotations(imageId) {
  try {
    const records = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");

    return records[imageId] || null;
  } catch {
    return null;
  }
}

// Save a corrected annotation set.
export function saveAnnotations(imageId, annotations) {
  if (!imageId) {
    throw new Error("Image ID is required.");
  }

  if (!Array.isArray(annotations)) {
    throw new Error("Annotations must be an array.");
  }

  const records = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");

  records[imageId] = {
    annotations,
    updatedAt: new Date().toISOString(),
  };

  localStorage.setItem(STORAGE_KEY, JSON.stringify(records));

  return records[imageId];
}

// Export annotations in YOLO detection format.
// Format: class_id x_center y_center width height
export function exportYOLO(annotations) {
  return annotations
    .map((box) => {
      const xCenter = box.x + box.width / 2;
      const yCenter = box.y + box.height / 2;

      return [
        box.classId ?? 0,
        xCenter.toFixed(6),
        yCenter.toFixed(6),
        box.width.toFixed(6),
        box.height.toFixed(6),
      ].join(" ");
    })
    .join("\n");
}
