import numpy as np

from transformer import TinyTransformer
from layers.output import OutputLayer
from functional.activations import softmax
from training.checkpoint import load_weights



transformer = TinyTransformer()
output_layer = OutputLayer()

# Load the learned weights
load_weights(
    transformer,
    output_layer
)


test_data = [
    ("hello", 2),
    ("pay", 2),
    ("send", 3),
    ("deposit", 4),
    ("fund", 4),
]


for text, target_id in test_data:


    hidden = transformer.forward(text)

    
    logits = output_layer.forward(hidden)

    
    probabilities = softmax(logits)

    
    last_probabilities = probabilities[-1]

    
    prediction_id = np.argmax(
        last_probabilities
    )

    
    prediction = transformer.tokenizer.decode(
        [prediction_id]
    )

    
    target = transformer.tokenizer.decode(
        [target_id]
    )

    print(
        f"Input: {text}"
    )

    print(
        f"Target: {target} "
        f"(ID {target_id})"
    )

    print(
        f"Prediction: {prediction} "
        f"(ID {prediction_id})"
    )

    print(
        f"Correct: "
        f"{prediction_id == target_id}"
    )

    print()