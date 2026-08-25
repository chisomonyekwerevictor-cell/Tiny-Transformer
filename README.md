 
# TinyTransformer

A small Transformer I built from scratch using Python and NumPy all because i wanted to understand first principle 

I built this project because I wanted to understand Transformers beyond just using them through PyTorch or another framework.

I kept coming across things like **self-attention, Query, Key, Value, embeddings, logits, backpropagation and gradient descent**, and I realised that I could explain some of these terms but didn't really understand how they all fit together.

So I decided to build a small Transformer myself and figure it out along the way.

This isn't meant to be a production-ready language model. It's a learning project.

## What I wanted to understand

While building this, I was trying to answer questions like:

 How does text become numbers?
 How do token IDs become embeddings?
 What are Query, Key and Value actually doing?
 How does self-attention decide what to focus on?
 Where do logits come from?
 Why do we need softmax?
 How does backpropagation calculate gradients?
 How does gradient descent actually change the model?
 How are trained weights saved?
 How does the model use those weights later during inference?

Instead of just reading about these things, I wanted to actually implement them.

## What I built

The model currently includes:

 Tokenization and a small vocabulary
 Token embeddings
 Positional embeddings
 Self-attention
 Multi-head attention
 Query, Key and Value projections
 Feed-forward networks
 GELU activation
 Layer normalization
 Residual connections
 Cross-entropy loss
 Backpropagation
 SGD optimizer
 Checkpoint saving and loading
 Inference

The main idea is roughly:

```text
Text
  ↓
Tokenizer
  ↓
Token IDs
  ↓
Embeddings + Positional Embeddings
  ↓
Transformer Blocks
  ↓
Output Layer
  ↓
Logits
  ↓
Softmax
  ↓
Prediction
```

I implemented the main pieces myself instead of using a ready-made Transformer implementation.

## The experiments

### 1. Can the model learn one example?

I started very small.

I trained the model on a single input-target relationship just to see whether the whole training pipeline actually worked.

The loss started at:

```text
Epoch 0: 6.289850
```

and eventually reached:

```text
Epoch 4900: 0.000312
```

The model was able to overfit that example.

That was actually a useful first milestone for me because it meant the forward pass, loss calculation, backpropagation, gradients and weight updates were working together.

### 2. What happens with more examples?

After getting the first experiment working, I increased the number of training examples.

This didn't go as smoothly.

The model became unstable and the loss eventually exploded.

Instead of ignoring that result, I reduced the dataset and tried again.

The second run looked much better:

```text
Epoch 0:    6.108355
Epoch 1000: 0.905382
Epoch 3000: 0.878797
Epoch 4900: 0.870302
```

I then tested the model:

| Input   | Target   | Prediction | Correct |
| ------- | -------- | ---------- | ------- |
| hello   | payment  | payment    | Yes     |
| pay     | payment  | payment    | Yes     |
| send    | transfer | payment    | No      |
| deposit | deposit  | deposit    | Yes     |
| fund    | deposit  | payment    | No      |

The result was:

**3/5 = 60% accuracy**

Obviously, 60% isn't an impressive model accuracy.

But that wasn't really the point of this experiment.

I wanted to see what changed when I moved from memorising one example to trying to learn several relationships. The model getting some predictions right and others wrong made that much more concrete for me.

## Some things that finally clicked

### Backpropagation isn't gradient descent

I used to think of these almost as the same thing.

Building the training loop helped me separate them:

**Backpropagation calculates the gradients.**

**SGD uses those gradients to update the weights.**

```text
Backpropagation
      ↓
Calculate gradients
      ↓
SGD
      ↓
Update weights
```

### Logits aren't probabilities

The output layer gives the model raw scores called logits.

Those aren't probabilities yet.

Softmax takes those scores and converts them into probabilities.

```text
Hidden representation
        ↓
Output layer
        ↓
Logits
        ↓
Softmax
        ↓
Probabilities
```

### Token IDs aren't embeddings

This one became much clearer once I implemented the embedding lookup.

A token ID is basically an index.

The embedding is the learned vector stored at that index.

```text
"hello"
   ↓
Token ID
   ↓
Embedding lookup
   ↓
Vector
```

### Checkpoints actually matter

I also learned why saving the model isn't just a nice extra feature.

After training, the model has learned weights. If I create a new model with randomly initialized weights, those learned parameters aren't there.

So I added checkpoint saving and loading for the NumPy weights.

That allows the trained model to be loaded again for inference.

## Training vs inference

Another thing that became clearer while building this was the difference between training and inference.

During training:

text
Input
  ↓
Transformer
  ↓
Logits
  ↓
Loss
  ↓
Backpropagation
  ↓
Gradients
  ↓
SGD
  ↓
Updated weights


During inference:

text
Input
  ↓
Transformer
  ↓
Logits
  ↓
Softmax
  ↓
Probabilities
  ↓
Prediction


The model isn't calculating a training loss or updating its weights during inference. It's just using what it learned.

## Project structure

text
Tiny-Transformer/
│
├── functional/
│   └── activations.py
│
├── layers/
│   ├── attention.py
│   ├── attention_head.py
│   ├── embeddings.py
│   ├── feed_forward.py
│   ├── layer_norm.py
│   ├── output.py
│   ├── position_embedding.py
│   └── transformer_block.py
│
├── losses/
│   └── cross_entropy.py
│
├── training/
│   ├── checkpoint.py
│   ├── dataset.py
│   ├── optimizer.py
│   └── trainer.py
│
├── inference.py
├── main.py
├── tokenizer.py
├── transformer.py
├── vocabulary.py
├── config.py
└── README.md


## What I used

* Python
* NumPy
* Git
* GitHub

I deliberately didn't use a ready-made PyTorch Transformer for the core implementation.

I wanted to understand the mechanics first before letting a framework handle them for me.

## my next goal now 

This project was really the beginning of my learning rather than the end of it.

Now that I've manually implemented many of the major pieces, I want to move on to PyTorch.

I'm interested in seeing what PyTorch actually abstracts away and comparing a framework implementation with what I had to build manually.

## why i built this

The biggest thing I got from this project wasn't getting a perfect prediction.

It was the change in how I think about Transformers.

I started with:

> "I know Transformers are important, but I don't really know what's happening inside them."

Now I can follow the data through the major parts of a Transformer and explain what those parts are doing.

I still have a lot to learn, but this project gave me a much better starting point.

**This is my first step toward understanding machine learning from the inside out.**
