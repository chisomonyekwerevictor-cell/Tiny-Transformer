from training.trainer import Trainer
from training.checkpoint import save_weights


trainer = Trainer(
    learning_rate=0.01
)


training_data = [
    ("hello", 2),
    ("pay", 2),
    ("send", 3),
    ("deposit", 4),
    ("fund", 4),

]


for epoch in range(5000):

    total_loss = 0

    for text, target in training_data:

        loss = trainer.train_step(
            text,
            [target]
        )

        total_loss += loss

    if epoch % 100 == 0:

        average_loss = (
            total_loss / len(training_data)
        )

        print(
            f"Epoch {epoch}: "
            f"{average_loss:.6f}"
        )


save_weights(
    trainer.transformer,
    trainer.output_layer
)