from collections import defaultdict, deque

import numpy as np

from src.coconut_core.contracts import TrackDecision


class HistoryVoter:

    def __init__(
        self,
        window_size=5,
        min_observations=3
    ):
        self.window_size = window_size
        self.min_observations = min_observations

        self.history = defaultdict(
            lambda: deque(
                maxlen=self.window_size
            )
        )


    def update(
        self,
        track_id,
        prediction
    ):

        self.history[track_id].append(
            prediction
        )

        observations = self.history[
            track_id
        ]

        if len(observations) < self.min_observations:
            return None

        classes = list(
            observations[0]
            .probabilities
            .keys()
        )

        mean_probs = {}

        for class_name in classes:

            values = [
                obs.probabilities[class_name]
                for obs in observations
            ]

            mean_probs[class_name] = float(
                np.mean(values)
            )

        final_stage = max(
            mean_probs,
            key=mean_probs.get
        )

        return TrackDecision(
            track_id=track_id,
            stage=final_stage,
            confidence=mean_probs[final_stage],
            num_observations=len(
                observations
            )
        )