
from deep_sort_realtime.deepsort_tracker import DeepSort


class CoconutTracker:
    """Quan ly DeepSORT cho bai toan tracking qua dua."""

    def __init__(self, config, use_gpu=False):
        self.tracker = DeepSort(
            max_age=config["max_age"],
            n_init=config["n_init"],
            max_iou_distance=config["max_iou_distance"],
            max_cosine_distance=config["max_cosine_distance"],
            nn_budget=config["nn_budget"],
            embedder="mobilenet",
            embedder_gpu=use_gpu,
            half=use_gpu,
            bgr=True,
        )

    def update(self, detections, frame, camera_transform=None, include_tentative=False):
        """
        detections:
            [
                ([left, top, width, height], confidence, "coconut"),
                ...
            ]

        frame: Anh BGR tu OpenCV.
        """
        if camera_transform is not None:
            from scripts.pipeline.stable_tracking import compensate_kalman
            for track in self.tracker.tracker.tracks:
                track.mean,track.covariance=compensate_kalman(track.mean,track.covariance,camera_transform)
        tracks = self.tracker.update_tracks(
            detections,
            frame=frame,
        )

        results = []

        for track in tracks:
            # Bo qua track chua duoc xac nhan
            if not track.is_confirmed() and not include_tentative:
                continue

            missed_frames = int(track.time_since_update)

            # Uu tien bbox tu detection that cua frame hien tai
            bbox = track.to_ltrb(
                orig=True,
                orig_strict=True,
            )

            predicted = bbox is None

            # Neu mat detection, dung bbox du doan cua Kalman Filter
            if predicted:
                bbox = track.to_ltrb()

            x1, y1, x2, y2 = map(int, bbox)

            results.append(
                {
                    "track_id": int(track.track_id),
                    "confirmed": track.is_confirmed(),
                    "bbox": [x1, y1, x2, y2],
                    "missed_frames": missed_frames,
                    "predicted": predicted,
                }
            )

        return results
