from collections import Counter


class YieldEstimator:

    def __init__(self):

        self.objects = {}


    def update(
        self,
        global_id,
        stage
    ):

        self.objects[
            global_id
        ] = stage


    def summary(self):

        counts = Counter(
            self.objects.values()
        )

        return {
            "coconut_flower":
                counts[
                    "coconut_flower"
                ],

            "young_coconut":
                counts[
                    "young_coconut"
                ],

            "mature_coconut":
                counts[
                    "mature_coconut"
                ],

            "total":
                len(
                    self.objects
                )
        }