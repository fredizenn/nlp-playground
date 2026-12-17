# Findings: Modules 4-7 (text representation, embeddings, transformers)

## 1. Talent matching challenge (TextRepresentation.ipynb)

### The problem

A company wants to recommend jobs to applicants automatically. There are six job descriptions (AI Engineer, Data Engineer,
BI Analyst, Sustainability Analyst, Supply Chain Analyst, Biomedical AI Specialist) and five applicant profiles. The
question isn't "build the perfect system" but **which text representation (TF-IDF, Word2Vec, GloVe or FastText) should
be used, and when?**

### What was done

1. **Human benchmark first.** I wrote down my own match and confidence for each applicant before running any model.
2. **Same pipeline for every method.** Tokenise, drop stop words, build one vector per document, cosine similarity, rank
   all six jobs. TF-IDF is fitted on the job + applicant texts. The three embeddings are **pre-trained**:

   | Method | Model | Trained on |
   |---|---|---|
   | Word2Vec | `word2vec-google-news-300` | Google News, ~100B words |
   | GloVe | `glove-wiki-gigaword-100` | Wikipedia + Gigaword, 6B tokens |
   | FastText | Facebook `cc.en.300.bin` (with subword n-grams) | Common Crawl, 600B tokens |

3. **Adversarial tests.** Applied the replacement table (synonyms, abbreviations, typos), then rewrote the profiles so
   every kind of change actually appears, then tested very short profiles where the typo/abbreviation is the only signal.
4. **Ambiguous candidates.** The example profile from the brief plus two of my own (ML for demand forecasting;
   deep learning on satellite images for environmental monitoring).
5. **Explainability.** An automatic explanation for every recommendation: exact keyword contributions for TF-IDF,
   shared words + closest word pairs for the embeddings.

### Why it was done this way

- **Why pre-trained models?** Training embeddings on 11 short texts produces noise (the Word2Vec notebook shows this).
  Pre-trained models make the comparison about the *methods*, not about how little data we have.
- **Why Facebook's FastText binary and not `fasttext-wiki-news-subwords-300` from gensim?** The gensim version only
  contains the final word vectors, not the character n-grams. That means it **can't** build vectors for unseen words,
  and handling unseen words is the main point of FastText.
- **Why normalise word vectors before averaging?** My first version used a plain average, and FastText matched the
  dashboard person (A4) to *Biomedical AI*. The cause: in FastText "AI" and "BI" have a vector length of ~5, while
  content words like "dashboards" are ~0.7, so one acronym took over the whole document vector. Normalising every word
  to length 1 gives each word an equal vote. It's applied to all three embeddings to keep things fair.
- **Why report the margin (#1 − #2)?** Getting the #1 job right says nothing about whether the method was sure. The
  margin shows when a method is basically guessing between two jobs.

### Results

**Clean profiles: everyone agrees.** All four methods pick the same job as I did for all five applicants (5/5).
The differences are in how clearly they decide:

| Margin #1 − #2 | TF-IDF | Word2Vec | GloVe | FastText |
|---|---|---|---|---|
| A1 | 0.18 | 0.22 | 0.13 | 0.20 |
| A2 | 0.30 | 0.16 | 0.09 | 0.12 |
| A3 | 0.33 | 0.35 | 0.23 | 0.31 |
| A4 | 0.08 | 0.05 | **0.02** | 0.05 |
| A5 | 0.54 | 0.38 | 0.17 | 0.31 |

TF-IDF scores 0.00 for every job without a shared word, so for 4 of 5 applicants it only produces a #1 and no real
ranking. GloVe squashes every score into 0.53–0.94, so everything looks like a decent match.

**Adversarial profiles: this is where the methods differ.**

| | TF-IDF | Word2Vec | GloVe | FastText |
|---|---|---|---|---|
| Rewritten profiles correct | 4/5 (A1 has **zero** shared words: no recommendation) | 5/5 | 5/5 | 5/5 |
| Short typo/abbreviation profiles correct | 1/4 | 2/4 | 1/4 | **3/4** |
| "datbase" (typo) | no match | unknown word | unknown word | → *database* (0.70) |
| "sustainabilty" (typo) | no match | → sustainability (0.61) | unknown word | → sustainability (0.78) |
| Similarity drop for A2 (one typo) | −0.109 | −0.024 | −0.025 | **−0.001** |

**Ambiguous profiles: margins collapse to 0.005–0.09**, compared with 0.13–0.28 on average for the clear profiles.

| Profile | My view | TF-IDF | Word2Vec | GloVe | FastText |
|---|---|---|---|---|---|
| C1: AI for business problems + presenting | BI or AI Eng | AI Eng | AI Eng | AI Eng | AI Eng |
| C2: ML for demand forecasting / inventory | Supply Chain | AI Eng | AI Eng | Supply Chain (margin 0.005) | AI Eng |
| C3: deep learning on satellite images for environment | Sustainability | Sustainability | Sustainability | Sustainability | Sustainability |

### Main findings

- **On well-written profiles the method doesn't matter.** All four were 5/5. The choice only matters once applicants
  use their own words.
- **TF-IDF breaks on synonyms.** "Conversational assistants, LLM, predictive modelling" shares no words with the AI
  Engineer ad, so TF-IDF has nothing. But it's **honest about it**: a zero score says "no evidence", while the
  embeddings always produce a ranking, even for profiles they misunderstand.
- **FastText is the only method that handles typos it has never seen.** This comes from its character n-grams:
  "datbase" shares most of its 3–6 letter pieces with "database".
- **None of the pre-trained models knows modern AI jargon.** All three think **"LLM" means a Master of Laws degree**
  (nearest neighbours: LL.M., LLB). "MLOps" is unknown to all of them. Their training data is from 2013–2018.
- **GloVe is the weakest here.** It has the smallest margins, a 400k lowercase vocabulary from 2014, and it thinks "bi"
  is a Chinese surname or a prefix.
- **None of the methods can tell the tool from the domain.** C2 is a supply-chain person who uses ML, but three of the
  four methods match them to AI Engineer because "machine learning models" appears word for word in that ad.
- **Explainability is the reverse of robustness.** TF-IDF explanations are exact (the shared words' contributions
  add up to the score). Embedding explanations are approximations, and for GloVe they're sometimes meaningless
  (*building ≈ large*).

### Recommendation

Use **pre-trained FastText (with subwords) as the matcher**, add **TF-IDF keyword evidence** next to every
recommendation, and **send low-margin cases to a recruiter** (for FastText, a margin under about 0.06 flags C1, C2 and
A4). Plain TF-IDF is enough only if the input is standardised (skill tags, a fixed taxonomy). Before real use: fine-tune
on the company's own job ads/CVs (or try sentence-transformer models) to fix the jargon gap, use a much larger labelled
test set, and audit for bias. Recruitment AI counts as **high-risk** under the EU AI Act.

---

## 2. Word2Vec vs FastText vs GloVe (Word2Vec.ipynb)

**Task 1: toy models trained on 6 sentences.**

| Pair | Word2Vec | FastText |
|---|---|---|
| machine ↔ learning | −0.210 | −0.088 |
| data ↔ science | 0.112 | −0.092 |
| artificial ↔ intelligence | −0.114 | −0.047 |

- The scores are basically random, even though "machine learning" appears three times. **The reason is gensim's
  downsampling** (`sample=1e-3`): in a 30-word corpus every word counts as "frequent", and the log shows only
  **10 of 30 words** were trained per epoch. With `sample=0` it flips to the other extreme: every pair of words is
  ~0.93 similar. Six sentences aren't enough either way.
- **Unseen words are the real difference.** Word2Vec raises `KeyError` for *machinex*, *engineering* and
  *data scientist*. FastText builds vectors from character n-grams: *machinex* → **machine (0.82)**,
  *engineering* → **engineers (0.70)**.

**Task 2: pre-trained GloVe.** Ranking: king–queen (0.75) > doctor–hospital (0.69) > teacher–university (0.59) >
data–science (0.41) > doctor–football (0.25). This mostly matches intuition, except data–science is lower than
expected. GloVe measures "used in similar contexts", and in Wikipedia/news "data" and "science" live in different contexts.

**Analogies** work well (king − man + woman = queen, paris − france + germany = berlin), but
**doctor − man + woman = nurse**, while the reverse gives *dr., brother, him*. That's gender bias picked up from the
news text the vectors were trained on.

---

## 3. Week 2 lab (NLP_Week2.ipynb)

All `???` placeholders are filled in, and every reflection question is answered, either in a markdown cell or as
comments in the code cell. Things that came out differently than the lab expected:

- **"Why is 'the' missing from the matrix?" It isn't.** `CountVectorizer()` keeps stop words by default. "the" is
  the most frequent column (6). Also, no word appears in all four documents.
- **Cleaning made the BoW *more* sparse** (71.2% → 73.3%). The removed words (the, very, and) were the dense
  columns, and the remaining content words mostly appear in only one or two reviews.
- **The bigram generator loops** ("the cat the cat ...") because greedy argmax with one word of memory turns
  the → cat → the into a cycle.
- **NER:** NLTK labels *Tesla* as PERSON (spaCy: ORG). spaCy tags *Q3 2026* as PERSON and misses all four medical
  entities (diabetes, hypertension, metformin, lisinopril). The dictionary approach finds them all.
- **"I saw her duck":** both taggers say NOUN, even though the sentence is genuinely ambiguous.
- **POS-filtered keywords:** all of article 1's words have the *same* TF-IDF score (0.2973), so the "top 5" is
  alphabetical. "change" gets tagged as a VERB when tagged on its own, but as a NOUN in context.
- **The 10-sentence Word2Vec model learns nothing useful.** The nearest neighbours are stop words, the analogies fail
  (king − man + woman = *wisdom*), and PCA shows no clusters.
- **spaCy's `en_core_web_md` gives dog–cat = 1.00.** The md model stores only 20,000 vector rows for ~685k words, and
  "dog" and "cat" literally share the same vector. Use `en_core_web_lg` or full GloVe for real similarity work.

---

## 4. Movie review sentiment with BERT (movies_bert.ipynb)

The encoder block from `transformer.ipynb` is turned into a positive/negative classifier on top of BERT (MiniLM)
embeddings. It gets 6/7 on new reviews, and fails only on negation ("not good"). The full pre-trained MiniLM with a
single sigmoid neuron on top gets 7/7. Full implementation and results: [README_movies_bert.md](README_movies_bert.md).

## 5. Next-word text generation (gen.ipynb)

A small GPT-style model: one `TransformerBlock` with a causal mask, trained to predict the next word on 8 short movie
sentences. The predicted probabilities match the word counts in the corpus, and 0.75 accuracy is the maximum possible
because some prompts have two correct answers. The generated sentences are all copies of training sentences. Full
implementation and results: [README_gen.md](README_gen.md).
