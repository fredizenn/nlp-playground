# Next-word text generation with a Transformer block (gen.ipynb)

## The problem

`gen.ipynb` started with a tokenizer and a tiny corpus of 8 short movie sentences (13 different words):

| | |
|---|---|
| the movie was great | i love this movie |
| the movie was boring | i hate this movie |
| the acting was great | i love the acting |
| the story was boring | the film was amazing |

The goal: build a small GPT-style model that reads a few words and predicts the next one, and use it to generate
text. In `transformer.ipynb` the encoder block was only run once with random weights. Here it gets wrapped in a
reusable `TransformerBlock` class, given a **causal mask** and actually **trained**.

## Implementation

### Step 1: training data

Every sentence is turned into "predict the next word" pairs by shifting it by one:

```
"the movie was great"
input  = [the,   movie, was  ]   → [1 3 2]
target = [movie, was,   great]   → [3 2 5]
```

All sentences have 4 words, so `max_len = 3` and `X_train` has shape **(8, 3)**. `pad_sequences` is still used so
shorter prompts work later during generation.

### Step 2: the model

```
word IDs (3)
   → TokenAndPositionEmbedding     word embedding + position embedding (32 dims)
   → TransformerBlock
        MultiHeadAttention(2 heads, use_causal_mask=True)
        Add & LayerNorm             ← residual 1
        Dense(64, relu) → Dense(32) ← feed-forward network
        Add & LayerNorm             ← residual 2
   → Dense(14)                      one score per word in the vocabulary
```

It's a real `tf.keras.Model`, so it can be compiled and trained, unlike the separate layers in `transformer.ipynb`.

| Change compared to transformer.ipynb | Why |
|---|---|
| `TransformerBlock` class | The same 5 steps (attention, add & norm, FFN, add & norm) in one reusable layer. |
| `use_causal_mask=True` | Each word can only look at itself and the words before it. Without this the model could just see the word it is supposed to predict. |
| Position embedding sized by `max_len` | In transformer.ipynb it was sized by the length of one sentence, so a longer sentence would crash. |
| Own trainable word embeddings | No MiniLM here. The vocabulary is only 14 words, so the model learns its own embeddings. |
| `Dense(vocab_size)` output | Gives a score for every possible next word, at every position. |

**Parameters (9,550 total, all trainable):**

| Part | Parameters |
|---|---|
| Word embedding (14 × 32) + position embedding (3 × 32) | 544 |
| Multi-head attention (Q, K, V, output) | 4,224 |
| FFN (32→64→32) | 4,192 |
| 2 × LayerNorm | 128 |
| Output layer (32→14) | 462 |

### Step 3: training

- Loss: sparse categorical cross-entropy (from logits). Optimiser: Adam with learning rate 0.01.
- 200 epochs, seed 42 (`tf.keras.utils.set_random_seed`).

### Step 4: generation

- `next_word_probs`: pad the prompt, run the model, take the prediction at the **last real word**, softmax, top 3.
- `generate`: greedy generation. Predict the next word, add it, repeat (up to 4 words in total).

### Step 5: causal mask check

I ran "the movie was" and "the movie love", which only differ in the last word. If the mask works, the predictions
at positions 0 and 1 have to be exactly the same.

## Results

**Training:** final loss 0.473, accuracy 0.75.

**Next-word probabilities (top 3):**

| Prompt | Prediction | In the corpus |
|---|---|---|
| the | movie 0.4, acting 0.2, film 0.2 | movie 2×, acting / story / film 1× each (out of 5) |
| the movie | was 1.0 | always "was" |
| the movie was | boring 0.5, great 0.5 | boring 1×, great 1× |
| i | love 0.67, hate 0.33 | love 2×, hate 1× |
| i love | this 0.5, the 0.5 | this 1×, the 1× |
| i hate this | movie 1.0 | always "movie" |

**Generated text (greedy):**

| Start | Output |
|---|---|
| the | the movie was boring |
| the story | the story was boring |
| i | i love this movie |
| i hate | i hate this movie |
| the film | the film was amazing |

**Causal mask check:** position 0 the same ✓, position 1 the same ✓, position 2 different (that's the position
that sees the changed word).

The notebook also has a plot of the training loss.

## Main findings

- **The model learned the corpus statistics almost exactly.** The probabilities match the counts in the corpus:
  after "the", movie gets 0.4 = 2/5, and after "i", love gets 0.67 = 2/3. That's exactly what a next-word model
  should learn: the probability of each word given the words before it.
- **0.75 accuracy is the maximum possible.** Some prompts have more than one correct next word in the corpus ("the
  movie was" → great *or* boring, "i love" → this *or* the, and "the" at the start has 5 possible continuations). The
  model can only pick one, so 6 of the 24 targets can never be right. 18/24 = 0.75, so the model got everything that
  can be got. The loss can't go to 0 for the same reason.
- **Every generated sentence is a copy of a training sentence.** With 8 sentences and 13 words the model just
  memorises the corpus. It can't produce anything new like "the acting was amazing", because that combination never
  appears. Real generators need far more text.
- **Greedy generation always picks the same word for ties.** boring/great are both 0.5, but boring is very slightly
  higher, so "the movie was ..." always ends with boring. Sampling from the probabilities instead would give both.
- **The causal mask works.** Changing the last word didn't change the predictions at earlier positions at all, so
  earlier words really can't see later ones. This is also why padding the prompt *after* the words is safe: the real
  words never look at the padding.

**Conclusion:** one small Transformer block with a causal mask is enough to learn next-word prediction on this corpus,
and the outputs match the corpus counts. But the corpus is so small that the model can only reproduce sentences it
has already seen. Generating genuinely new text would need a much bigger corpus (and usually several stacked blocks).
