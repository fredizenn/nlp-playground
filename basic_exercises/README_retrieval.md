# Retrieval on a PDF: BM25 vs Dense vs Hybrid

Notebooks: `BM25.ipynb`, `DenseRetrieval.ipynb`, `HybridRetrieval.ipynb`

## The problem

Given a question, find the page of a PDF that answers it. The PDF is our seminar deck
`PEGASUS and Mistral 7B.pdf` (18 slides: 8 on PEGASUS, 8 on Mistral 7B, plus a references slide and a thank-you
slide). I compared three ways of ranking the pages:

| Method | Idea | Library |
|---|---|---|
| **BM25** | score pages by overlapping words, weighting rare words more and correcting for page length | `rank_bm25.BM25Okapi` |
| **Dense** | turn each page and query into a 384-dim embedding, rank by cosine similarity | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| **Hybrid** | combine both rankings: RRF (rank-based) or weighted sum of min-max-normalised scores | own code |

## What was done

1. **Text extraction** with `pypdf` (`PdfReader(...).pages[i].extract_text()`).
2. **Chunking: one page = one document.** Each slide is short (longest one is 164 word pieces, under MiniLM's
   256 limit, so nothing gets cut off) and usually covers one topic, so a page is a natural unit, and every hit
   points straight back to a slide number.
3. **BM25 preprocessing:** lowercase, keep `[a-z0-9]+` tokens, drop a small stopword list. No stemming.
4. **Dense:** embeddings normalised, so a dot product = cosine similarity.
5. **Hybrid:**
   - RRF: `1/(60 + rank_bm25) + 1/(60 + rank_dense)`, tied BM25 scores share an average rank
   - weighted: `alpha * minmax(bm25) + (1 - alpha) * minmax(dense)`, alpha swept from 0 to 1
6. **Evaluation:** 10 queries. I read every slide and wrote down which page(s) answer each query.
   - 4 *keyword* queries that reuse words from the slides (e.g. "sliding window attention")
   - 6 *reworded* queries meant to avoid the slides' own words (e.g. "can it run on a single graphics card" for the
     "SINGLE-GPU FRIENDLY" slide)
   - metrics: hit@1 (answer ranked first), hit@3, and MRR (1 / rank of the first correct page)

## Results

### All 18 pages

| Method | hit@1 | hit@3 | MRR | MRR keyword | MRR reworded |
|---|---|---|---|---|---|
| **BM25** | **0.7** | **0.9** | **0.80** | **0.71** | 0.85 |
| Dense | 0.4 | 0.7 | 0.62 | 0.49 | 0.70 |
| Hybrid RRF | 0.6 | 0.8 | 0.72 | 0.52 | 0.85 |
| Hybrid weighted (alpha=0.5) | 0.6 | 0.9 | 0.73 | 0.54 | **0.86** |

### Without the hub slides (1 = title, 17 = references, 18 = thank-you)

| Method | hit@1 | hit@3 | MRR |
|---|---|---|---|
| **BM25** | **0.8** | 0.9 | **0.87** |
| Dense | 0.5 | **1.0** | 0.72 |
| Hybrid RRF | 0.7 | 0.9 | 0.82 |
| Hybrid weighted (alpha=0.5) | 0.7 | 0.9 | 0.82 |

### Alpha sweep (weighted hybrid, all pages)

| alpha | 0.0 (dense) | 0.2 | 0.4 | 0.5 | 0.6 | 0.8 | 1.0 (BM25) |
|---|---|---|---|---|---|---|---|
| MRR | 0.62 | 0.68 | 0.72 | 0.73 | 0.80 | 0.79 | 0.80 |

The score goes up as more weight moves to BM25 and levels off from 0.6. Giving dense more than ~40% of the weight
only hurts on this deck.

## Compare and contrast

| | BM25 | Dense | Hybrid |
|---|---|---|---|
| Matches on | exact words | meaning (in theory) | both |
| Result here | best overall (0.80 MRR) | worst (0.62) | in between (0.72-0.73) |
| Good at | rare, distinctive terms: numbers, model names, "GPU", "KV heads", "buffer" | giving every page a graded score, related-topic hits (ROUGE query → results, trust and takeaway slides) | fixing dense's mistakes when BM25 has a strong match |
| Needs | nothing, no model, instant | a model download + encoding every page | both indexes + a fusion rule (+ alpha to tune) |
| Explainable? | yes, you can see which words matched | no, it's a similarity of two vectors | partly |

### Where each one is strong

- **BM25** did best because this PDF is short and full of distinctive technical terms (KV heads, rolling buffer,
  GPU, XSum, 4,096). Even my "reworded" queries usually had one of those words in them, and a single rare word
  shared with only one slide is enough for BM25 to win.
- **Dense** was the only method that got the answer into the top 3 for *every* query once the hub slides were
  removed (hit@3 = 1.0). It's better at "roughly the right area" than at the exact right slide.
- **Hybrid** fixed two of dense's mistakes ("is the summarizer trustworthy according to people" → slide 6, "does
  a high score mean the output is factually correct" → slide 7) by following BM25's strong match.

## Weaknesses

### BM25
- **Zero-score problem.** For most queries 10-17 of the 18 pages score exactly 0. Those pages are tied, so their
  order is just page order and means nothing. For "ROUGE evaluation results", 17/18 pages score 0, because the word
  "ROUGE" never appears in the deck (the slides only say "score" and "the standard metric").
- **No synonyms, no word forms.** "unannotated articles" can't match "plain text"; without stemming even
  "summary" vs "summaries" counts as two different words.
- **Rewards repetition, not explanation.** For "gap sentence pre-training" the title slide and the references slide
  win because they contain the paper title word for word. The slide that actually explains gap sentences (3) comes
  third.

### Dense
- **Hub pages.** The title slide was the top result for 4 of 10 queries. Slides that list *every* topic of the
  talk (title, references) end up with an embedding close to any question about it.
- **Note-form slide text** ("32 QUERY → 8 KV HEADS", "4,097 MOD 4,096 = 1") is far from the full sentences
  MiniLM was trained on, so it doesn't capture much meaning from it.
- **Didn't deliver on its main promise.** The one truly word-free query ("training signal from unannotated
  articles" vs "labelled summaries are scarce. Plain text is not") was missed by dense as well.
- **Input limit.** MiniLM truncates at 256 word pieces. Fine for slides, but with pages from a book anything past
  ~200 words on a page would be ignored, so chunks would have to be smaller.
- Black box: hard to say *why* a page ranked high.

### Hybrid
- **Only helps when the errors are complementary.** Here every query BM25 got wrong, dense also got wrong. So the
  hybrid could never beat BM25. It just averaged a good and a weaker method.
- **Extra settings to choose:** the fusion method, RRF's k, alpha. I picked alpha on the same 10 queries I
  evaluated on, so the best alpha is optimistic.
- **Sensitive to small details.** The same RRF formula gave 5/10 in `DenseRetrieval.ipynb` (BM25 ties broken by
  page order) and 6/10 here (ties share an average rank).
- Costs the most: two indexes and two searches per query.

### Shared / about the experiment itself
- **10 queries is tiny.** One query = 0.1 hit@1, so differences of 0.1 are basically noise.
- I wrote the queries and the answer labels myself. "sliding window attention" → slide 9 is counted wrong, but
  slide 9 literally says "grouped-query attention and a sliding window cache", so that's partly my labelling.
- Page-level chunking only works because slides are short and single-topic. It wouldn't work for the 545-page
  textbook in the parent folder.

## Main findings

1. **BM25 was the best method on this PDF** (MRR 0.80 vs 0.62 dense, 0.72-0.73 hybrid). On a short, jargon-heavy
   document where queries reuse its terms, word matching is hard to beat, and it needs no model.
2. **Dense retrieval isn't automatically better.** It found the right area (good hit@3) but often not the exact
   slide, and it was pulled toward overview slides.
3. **A hybrid is only as good as the disagreement between its parts.** It reliably beat dense, but couldn't beat
   BM25 because dense never got something right that BM25 got wrong.
4. **Cleaning the index beat every fusion trick.** Removing the 3 hub slides improved all four methods (BM25 MRR
   0.80 → 0.87, dense 0.62 → 0.72). This was the single biggest improvement in the whole experiment.
5. To see dense/hybrid actually pay off, I'd need longer prose documents, many more (genuinely reworded) queries,
   and probably a stronger embedding model than MiniLM.
