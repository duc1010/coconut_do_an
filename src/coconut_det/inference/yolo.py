from ultralytics import YOLO

from src.coconut_core.contracts import (
    Detection
)


class YOLODetector:

    def __init__(
        self,
        weights,
        confidence=0.25,
        iou=0.45,
        device=0
    ):

        self.model = YOLO(
            str(weights)
        )

        self.confidence = confidence
        self.iou = iou
        self.device = device


    def predict(
        self,
        frame,
        frame_index
    ):

        result = self.model.predict(

            frame,

            conf=self.confidence,

            iou=self.iou,

            device=self.device,

            verbose=False

        )[0]


        detections = []


        if result.boxes is None:

            return detections


        for box in result.boxes:

            xyxy = (
                box.xyxy[0]
                .cpu()
                .tolist()
            )

            confidence = float(
                box.conf[0]
            )


            x1, y1, x2, y2 = map(
                int,
                xyxy
            )


            detections.append(

                Detection(

                    frame_index=
                        frame_index,

                    bbox=(
                        x1,
                        y1,
                        x2,
                        y2
                    ),

                    confidence=
                        confidence,

                    class_id=0
                )
            )


        return detections