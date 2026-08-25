import numpy as np

import numpy as np


def save_weights(transformer, output_layer):

    
    np.save(
        "embedding.npy",
        transformer.embedding.W
    )

    
    np.save(
        "position_embedding.npy",
        transformer.position.W
    )

    
    for i, block in enumerate(transformer.blocks):

        # Attention heads
        for j, head in enumerate(block.attention.heads):

            np.save(
                f"block_{i}_head_{j}_Wq.npy",
                head.Wq
            )

            np.save(
                f"block_{i}_head_{j}_Wk.npy",
                head.Wk
            )

            np.save(
                f"block_{i}_head_{j}_Wv.npy",
                head.Wv
            )

        
        np.save(
            f"block_{i}_attention_Wo.npy",
            block.attention.Wo
        )

        
        np.save(
            f"block_{i}_layernorm1_gamma.npy",
            block.layer_norm1.gamma
        )

        np.save(
            f"block_{i}_layernorm1_beta.npy",
            block.layer_norm1.beta
        )

        
        np.save(
            f"block_{i}_ffn_W1.npy",
            block.feed_forward.W1
        )

        np.save(
            f"block_{i}_ffn_W2.npy",
            block.feed_forward.W2
        )

        
        np.save(
            f"block_{i}_layernorm2_gamma.npy",
            block.layer_norm2.gamma
        )

        np.save(
            f"block_{i}_layernorm2_beta.npy",
            block.layer_norm2.beta
        )

    
    np.save(
        "output_Wo.npy",
        output_layer.Wo
    )






def load_weights(transformer, output_layer):

    
    transformer.embedding.W = np.load(
        "embedding.npy"
    )

    
    transformer.position.W = np.load(
        "position_embedding.npy"
    )

    
    for i, block in enumerate(transformer.blocks):

        
        for j, head in enumerate(block.attention.heads):

            head.Wq = np.load(
                f"block_{i}_head_{j}_Wq.npy"
            )

            head.Wk = np.load(
                f"block_{i}_head_{j}_Wk.npy"
            )

            head.Wv = np.load(
                f"block_{i}_head_{j}_Wv.npy"
            )

        
        block.attention.Wo = np.load(
            f"block_{i}_attention_Wo.npy"
        )

        
        block.layer_norm1.gamma = np.load(
            f"block_{i}_layernorm1_gamma.npy"
        )

        block.layer_norm1.beta = np.load(
            f"block_{i}_layernorm1_beta.npy"
        )

        
        block.feed_forward.W1 = np.load(
            f"block_{i}_ffn_W1.npy"
        )

        block.feed_forward.W2 = np.load(
            f"block_{i}_ffn_W2.npy"
        )

        
        block.layer_norm2.gamma = np.load(
            f"block_{i}_layernorm2_gamma.npy"
        )

        block.layer_norm2.beta = np.load(
            f"block_{i}_layernorm2_beta.npy"
        )

    
    output_layer.Wo = np.load(
        "output_Wo.npy"
    )