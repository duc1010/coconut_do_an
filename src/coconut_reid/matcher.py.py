import numpy as np


class ReIDMatcher:

    def __init__(
        self,
        similarity_threshold=0.85
    ):

        self.threshold = (
            similarity_threshold
        )

        self.gallery = {}

        self.next_global_id = 1


    def cosine_similarity(
        self,
        a,
        b
    ):

        a = np.asarray(
            a,
            dtype=np.float32
        )

        b = np.asarray(
            b,
            dtype=np.float32
        )

        denominator = (
            np.linalg.norm(a)
            *
            np.linalg.norm(b)
        )


        if denominator == 0:

            return 0.0


        return float(

            np.dot(
                a,
                b
            )
            /
            denominator
        )


    def assign(
        self,
        embedding,
        stage
    ):

        best_id = None
        best_score = 0.0


        for global_id, item in (
            self.gallery.items()
        ):

            if (
                item["stage"]
                != stage
            ):

                continue


            score = (
                self.cosine_similarity(

                    embedding,

                    item[
                        "embedding"
                    ]
                )
            )


            if score > best_score:

                best_score = score
                best_id = global_id


        if (
            best_id is not None
            and
            best_score
            >= self.threshold
        ):

            return best_id


        global_id = (
            self.next_global_id
        )

        self.next_global_id += 1


        self.gallery[
            global_id
        ] = {

            "embedding":
                embedding,

            "stage":
                stage
        }


        return global_id