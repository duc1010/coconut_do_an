import torch

from sklearn.metrics import (
    accuracy_score,
    f1_score
)


class TrainingEngine:

    def __init__(
        self,
        model,
        criterion,
        optimizer,
        device,
        gradient_accumulation=1
    ):

        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device

        self.gradient_accumulation = max(
            1,
            gradient_accumulation
        )

        self.use_amp = (
            self.device.type == "cuda"
        )

        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.use_amp
        )


    def train_epoch(
        self,
        loader
    ):

        self.model.train()

        total_loss = 0.0

        y_true = []
        y_pred = []

        self.optimizer.zero_grad(
            set_to_none=True
        )


        for step, (
            images,
            labels
        ) in enumerate(
            loader,
            start=1
        ):

            images = images.to(
                self.device
            )

            labels = labels.to(
                self.device
            )


            with torch.amp.autocast(
                device_type="cuda",
                enabled=self.use_amp
            ):

                outputs = self.model(
                    images
                )

                loss = self.criterion(
                    outputs,
                    labels
                )

                loss_for_backward = (
                    loss
                    / self.gradient_accumulation
                )


            self.scaler.scale(
                loss_for_backward
            ).backward()


            if (
                step
                % self.gradient_accumulation
                == 0
                or
                step == len(loader)
            ):

                self.scaler.step(
                    self.optimizer
                )

                self.scaler.update()

                self.optimizer.zero_grad(
                    set_to_none=True
                )


            total_loss += (
                loss.item()
                * labels.size(0)
            )


            predictions = outputs.argmax(
                dim=1
            )


            y_true.extend(
                labels
                .detach()
                .cpu()
                .numpy()
            )

            y_pred.extend(
                predictions
                .detach()
                .cpu()
                .numpy()
            )


        epoch_loss = (
            total_loss
            / len(loader.dataset)
        )


        epoch_acc = accuracy_score(
            y_true,
            y_pred
        )


        epoch_macro_f1 = f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )


        return {
            "loss": epoch_loss,
            "accuracy": epoch_acc,
            "macro_f1": epoch_macro_f1
        }


    def evaluate_epoch(
        self,
        loader
    ):

        self.model.eval()

        total_loss = 0.0

        y_true = []
        y_pred = []


        with torch.no_grad():

            for images, labels in loader:

                images = images.to(
                    self.device
                )

                labels = labels.to(
                    self.device
                )


                with torch.amp.autocast(
                    device_type="cuda",
                    enabled=self.use_amp
                ):

                    outputs = self.model(
                        images
                    )

                    loss = self.criterion(
                        outputs,
                        labels
                    )


                total_loss += (
                    loss.item()
                    * labels.size(0)
                )


                predictions = outputs.argmax(
                    dim=1
                )


                y_true.extend(
                    labels
                    .detach()
                    .cpu()
                    .numpy()
                )

                y_pred.extend(
                    predictions
                    .detach()
                    .cpu()
                    .numpy()
                )


        epoch_loss = (
            total_loss
            / len(loader.dataset)
        )


        epoch_acc = accuracy_score(
            y_true,
            y_pred
        )


        epoch_macro_f1 = f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )


        return {
            "loss": epoch_loss,
            "accuracy": epoch_acc,
            "macro_f1": epoch_macro_f1
        }