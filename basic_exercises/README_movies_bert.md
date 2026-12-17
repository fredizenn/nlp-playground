# Movie review sentiment with BERT (movies_bert.ipynb)

## The problem

The task in the notebook: *"Form a review and classify as positive or negative using BERT. Refer to the structure from
transformer.ipynb."* The training data is just 8 short reviews: 4 positive (label 1) and 4 negative (label 0).

| Positive (1) | Negative (0) |
|---|---|
| I love this movie | I hate this movie |
| This film is amazing | Terrible film |
| Very good acting | Very boring story |
| Excellent story | Worst acting ever |

So the goal is to take the encoder block built step by step in `transformer.ipynb`, turn it into a classifier, and
then check it on reviews I wrote myself.

## Implementation

The model is `sentence-transformers/all-MiniLM-L6-v2`, the same one used in `transformer.ipynb`. MiniLM is a
small BERT model: it has the same tokenizer (WordPiece, BERT vocabulary) and architecture, but only 6 layers and
384 dimensions.

### Step 1: tokens and embeddings

- Each review is tokenised with the MiniLM tokenizer (`add_special_tokens=False`, like in `transformer.ipynb`, so no
  `[CLS]`/`[SEP]`).
- Reviews have different lengths (2–4 tokens), so everything is padded to `MAX_LEN = 12`. The extra space is so the
  new test reviews fit too.
- The tokenizer also returns an **attention mask** (1 = real token, 0 = `[PAD]`).
- The token IDs go through BERT's input embedding layer (`minilm.get_input_embeddings()`) and are converted from
  PyTorch to a TensorFlow tensor.

Result: `X_train` with shape **(8, 12, 384)** and `mask_train` with shape **(8, 12)**.

### Step 2: the encoder block (same structure as transformer.ipynb)

```
token embeddings (12 × 384)
   + positional embedding          ← Embedding(12, 384), learned
   → MultiHeadAttention(2 heads, key_dim 192)   ← with attention mask
   → Add & LayerNorm
   → Dense(768, relu) → Dense(384)              ← feed-forward network
   → Add & LayerNorm
   → masked mean pooling            (12 × 384 → 384)
   → Dense(1, sigmoid)              → p(positive)
```

The layers, sizes and residual + normalisation steps are the same as in `transformer.ipynb` (and its
`transformer_encoder` function). What I had to add to turn it into a classifier:

| Addition | Why |
|---|---|
| `attention_mask` passed to `MultiHeadAttention` | Without it, real words would also attend to the `[PAD]` positions. |
| `AddPosition` layer | In transformer.ipynb the position embedding was applied directly to one tensor. As a Keras layer, it gets trained together with the rest. |
| `MeanPool` layer (masked) | The encoder outputs one vector per token, but the classifier needs one per review. Only real tokens are averaged, so the length of the padding doesn't change the result. |
| `Dense(1, sigmoid)` | Outputs a probability between 0 and 1. ≥ 0.5 → positive. |

Everything is built as one Keras functional model with two inputs (embeddings + mask).

**Parameters (1,188,865 total, all trainable):**

| Part | Parameters |
|---|---|
| Positional embedding (12 × 384) | 4,608 |
| Multi-head attention (Q, K, V, output) | 591,360 |
| 2 × LayerNorm | 1,536 |
| FFNN (384→768→384) | 590,976 |
| Output neuron | 385 |

BERT's embedding layer itself isn't trained: the embeddings are computed once and fed in as fixed inputs.

### Step 3: training

- Loss: binary cross-entropy. Optimiser: Adam with learning rate 1e-4.
- 30 epochs, batch size 4, seed 42 (`tf.keras.utils.set_random_seed`).

### Step 4: classifying new reviews

I wrote 7 reviews that aren't in the training data, to test different things:

| Review | True label | What it tests |
|---|---|---|
| I love the acting | pos | training words, new combination |
| The story is boring | neg | training words, new combination |
| Amazing story and good acting | pos | longer, several positive words |
| I hate this boring film | neg | several negative words |
| A fantastic movie | pos | **unseen word** (*fantastic*) |
| Awful and dull film | neg | **unseen words** (*awful*, *dull*) |
| This movie is not good | neg | **negation** |

### Comparison: the full pre-trained BERT

The model above only uses BERT's tokenizer and **input** embeddings. The encoder block on top is new and trained from
scratch on 8 sentences. To see how much the pre-trained layers matter, I also ran the **complete** MiniLM
(`model.encode`: all 6 pre-trained layers + mean pooling → one 384 vector per review). Only a single `Dense(1, sigmoid)` is
trained on top of it (Adam 1e-2, 100 epochs).

## Results

**Training:** final loss 0.0055, accuracy 1.0. The 8 reviews are learned perfectly, but with 1.2M parameters and
8 examples that is expected and says nothing about generalisation.

**New reviews** (p = predicted probability of positive):

| New review | Own encoder block | Full pre-trained MiniLM |
|---|---|---|
| I love the acting | pos (0.981) | pos (0.929) |
| The story is boring | neg (0.168) | neg (0.073) |
| Amazing story and good acting | pos (0.993) | pos (0.923) |
| I hate this boring film | neg (0.003) | neg (0.022) |
| A fantastic movie | pos (0.846) | pos (0.862) |
| Awful and dull film | neg (0.077) | neg (0.075) |
| This movie is not good | **pos (0.991)** ✗ | neg (0.239) ✓ |
| **Correct** | **6/7** | **7/7** |

The notebook also has a plot of the training loss and a bar chart comparing both models' probabilities for
every new review.

## Main findings

- **The transformer.ipynb structure works as a classifier.** With the mask, the pooling and a sigmoid on top, the
  encoder block classifies all reviews that use familiar words correctly and with high confidence.
- **Unseen words are handled thanks to BERT's embeddings.** *Fantastic*, *awful* and *dull* never appear in the
  training data, but they're still classified correctly (0.85 and 0.08). BERT's pre-trained embeddings already put
  *fantastic* close to *amazing/excellent* and *awful* close to *terrible*, so the classifier transfers.
- **Negation is where my encoder fails.** *"This movie is not good"* gets 0.99 positive, which is the most confident
  wrong answer in the whole test. There is no "not" anywhere in the 8 training reviews, so the model only learned
  "good → positive". One attention layer trained on 8 sentences has no chance to learn that "not" flips the meaning.
- **The full pre-trained MiniLM gets 7/7, including the negation.** Its 6 layers were trained on huge amounts of text
  and have seen "not good" many times, so the sentence vector already encodes that the meaning is flipped. Only one
  neuron (385 parameters) had to be trained, compared with 1.2M for my encoder.
- **Its probabilities are also more cautious** (0.92–0.93 instead of 0.98–0.99 for clear positives, 0.24 for the
  negation). The model trained from scratch is overconfident because it memorised the training set.

**Conclusion:** with so little data, the useful part of BERT is the *pre-trained* part. Building the encoder block
myself shows how a transformer works inside, but for real sentiment classification the better approach is to use
BERT's full pre-trained encoder and train only a small head on top (or fine-tune it). Training new layers from scratch
needs far more than 8 examples. A proper evaluation would also need a real test set (e.g. IMDb) instead of 7
hand-written reviews.
