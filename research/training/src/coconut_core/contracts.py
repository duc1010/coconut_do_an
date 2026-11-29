from dataclasses import dataclass
from typing import Dict, Tuple


BBox = Tuple[int, int, int, int]


@dataclass
class Detection:
    frame_index: int
    bbox: BBox
    confidence: float
    class_id: int = 0


@dataclass
class TrackedObject:
    frame_index: int
    track_id: int
    bbox: BBox
    confidence: float


@dataclass
class StagePrediction:
    stage: str
    confidence: float
    probabilities: Dict[str, float]


@dataclass
class TrackPrediction:
    frame_index: int
    track_id: int
    bbox: BBox
    prediction: StagePrediction


@dataclass
class TrackDecision:
    track_id: int
    stage: str
    confidence: float
    num_observations: int


@dataclass
class GlobalObject:
    global_id: int
    stage: str
    confidence: float