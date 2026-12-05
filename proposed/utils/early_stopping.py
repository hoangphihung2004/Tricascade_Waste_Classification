import logging

logger = logging.getLogger(__name__)


class EarlyStopping:
    """
    Early Stopping monitor supporting the 2 configured modes:
      - monitor='loss': pass score = -val_loss (higher is better)
      - monitor='accuracy': pass score = val_accuracy (higher is better)
    """

    def __init__(self, patience: int = 30, delta: float = 0.0, verbose: bool = True) -> None:
        self.patience = int(patience)
        self.delta = float(delta)
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def reset(self) -> None:
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def step(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            self.counter = 0
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                logger.info(f"Early Stopping: {self.counter}/{self.patience} epochs without improvement.")
            if self.counter >= self.patience:
                self.early_stop = True
                logger.warning(
                    f"Early Stopping triggered after {self.patience} consecutive epochs without improvement "
                    f"(delta={self.delta})."
                )
        else:
            self.best_score = score
            self.counter = 0

        return self.early_stop
