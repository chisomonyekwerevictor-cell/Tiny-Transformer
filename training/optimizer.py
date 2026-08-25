import numpy as np
class SGD:

    def __init__(self, learning_rate):

        self.learning_rate = learning_rate

    def step(self, transformer, output_layer):

        
        # Embedding
        

        transformer.embedding.W -= (
            self.learning_rate *
            transformer.embedding.dW
        )

        
        # Position Embedding
        

        transformer.position.W -= (
            self.learning_rate *
            transformer.position.dW
        )

        
        # Transformer Blocks
        

        for block in transformer.blocks:

            
            # Multi-Head Attention
            

            attention = block.attention

            attention.Wo -= (
                self.learning_rate *
                attention.dWo
            )

            for head in attention.heads:

                head.Wq -= (
                    self.learning_rate *
                    head.dWq
                )

                head.Wk -= (
                    self.learning_rate *
                    head.dWk
                )

                head.Wv -= (
                    self.learning_rate *
                    head.dWv
                )

            
            # Feed Forward
            

            ffn = block.feed_forward

            ffn.W1 -= (
                self.learning_rate *
                ffn.dW1
            )

            ffn.W2 -= (
                self.learning_rate *
                ffn.dW2
            )

            
            # LayerNorm
            

            block.layer_norm1.gamma -= (
                self.learning_rate *
                block.layer_norm1.dgamma
            )

            block.layer_norm1.beta -= (
                self.learning_rate *
                block.layer_norm1.dbeta
            )

            block.layer_norm2.gamma -= (
                self.learning_rate *
                block.layer_norm2.dgamma
            )

            block.layer_norm2.beta -= (
                self.learning_rate *
                block.layer_norm2.dbeta
            )

        
        # Output Layer
        

        output_layer.Wo -= (
            self.learning_rate *
            output_layer.dWo
        )

    def zero_grad(self, transformer, output_layer):

        
        # Embedding
        

        transformer.embedding.dW.fill(0)

        
        # Position Embedding

        transformer.position.dW.fill(0)

        
        # Transformer Blocks
        

        for block in transformer.blocks:

            attention = block.attention

            attention.dWo.fill(0)

            for head in attention.heads:

                head.dWq.fill(0)
                head.dWk.fill(0)
                head.dWv.fill(0)

            block.feed_forward.dW1.fill(0)
            block.feed_forward.dW2.fill(0)

            block.layer_norm1.dgamma.fill(0)
            block.layer_norm1.dbeta.fill(0)

            block.layer_norm2.dgamma.fill(0)
            block.layer_norm2.dbeta.fill(0)

        
        

        