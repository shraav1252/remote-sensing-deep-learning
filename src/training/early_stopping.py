class EarlyStopping:

    def __init__(
        self,
        patience=3,
        min_delta=0.001,
    ):

        self.patience = patience
        self.min_delta = min_delta

        self.best_score = None
        self.counter = 0
        self.should_stop = False

    def __call__(self, val_score):

        if self.best_score is None:

            self.best_score = val_score
            return

        if val_score > self.best_score + self.min_delta:

            self.best_score = val_score
            self.counter = 0

        else:

            self.counter += 1

            print(
                f"Early stopping counter: "
                f"{self.counter}/{self.patience}"
            )

            if self.counter >= self.patience:

                self.should_stop = True

                print(
                    "\n🛑 Early stopping triggered."
                )