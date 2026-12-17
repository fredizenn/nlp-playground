# University FAQ Search Engine with TF-IDF

**Notebook:** [faq_search.ipynb](faq_search.ipynb) · Exercise 2, Module 2 & 3 NLP Challenge

## The problem

A university has eight FAQ questions (student visa, thesis deadline, exam registration, timetable, internship, failed
exam, residence permit, elective modules). Students search in their own words:

| Query ID | Student query | Best FAQ |
|---|---|---|
| visa | "My visa is expiring soon. What should I do?" | Q1 (visa), Q7 (residence permit) also useful |
| training | "I want to complete practical training at a company." | Q5 (internship) |
| classes | "Where can I see my classes?" | Q4 (timetable) |
| exam | "I did not pass my exam." | Q6 (failed exam), Q3 (exam registration) also useful |

The task: fit TF-IDF on the FAQs, transform the queries with the same vectorizer, return the top three FAQs with
scores, and inspect cases where the relevant FAQ scores low. The "best FAQ" column above is our own judgement, used
only to evaluate results.

## What was done

1. **Baseline search.** Fit `TfidfVectorizer` (default settings) on the FAQ questions only, then transformed the
   queries with that same fitted vectorizer. For each query, listed which words were kept and which were dropped
   because they never appear in any FAQ.
2. **Top-3 retrieval.** Ranked FAQs by cosine similarity. A score of exactly 0 is shown as "no match", not padded
   with arbitrary zero-score results.
3. **Failure diagnosis.** For each query: the best FAQ's score and rank, the actual top result, and the exact words
   that produced each score.
4. **One fix per failure type,** compared using hit@1 (right answer ranked first), hit@3 (right answer in the top 3)
   and MRR (average of 1 / rank of the first right answer):
   - stopword removal, aimed at filler words beating topic words
   - character n-grams (`char_wb`, 3–5 characters), aimed at word-form differences
   - FAQ expansion (alternative phrasings added to each FAQ) + stopwords, aimed at synonyms

## Why it was done this way

- **Fit on the FAQs only:** that's what the task specifies, and it's realistic: the FAQs are the searchable collection.
  It also means the FAQ wording defines the system's entire vocabulary, which turns out to be the root problem.
- **Diagnose before fixing:** the four queries fail for three *different* reasons. A single tweak (e.g. just removing
  stopwords) can't fix all of them, and it can make some worse.
- **Kept to basic TF-IDF** (scikit-learn only) to match the course scope. Embeddings are discussed in the reflection
  but not used.

## Results

**Baseline failures:**

| Query | Top result | Why |
|---|---|---|
| visa | ❌ Q2 thesis deadline (0.41) | Shares `what`, `is`, `my`; Q1 shares only `visa` (0.26) |
| training | ❌ no match | `practical`, `training`, `company` are not in the FAQ vocabulary, so the query vector is empty |
| classes | ✅ Q4 timetable (0.60) | Right answer, but matched on `where`, `can`, `my`, not on meaning |
| exam | ❌ Q7 residence permit (0.32) | `exam` ≠ `examination`; the only overlap is `my` |

**Comparison:**

| Method | hit@1 | hit@3 | MRR |
|---|---|---|---|
| TF-IDF (default) | 1/4 | 2/4 | 0.38 |
| TF-IDF + stopwords | 1/4 | 1/4 | 0.25 |
| TF-IDF character n-grams (3–5) | 2/4 | 3/4 | 0.68 |
| FAQ expansion + stopwords | 4/4 | 4/4 | 1.00 |

**Main findings:**

- **Removing stopwords is a trade-off.** It fixes `visa` (Q1, 0.61), but for `classes` and `exam` the filler words
  were the only overlap, so those queries drop to no match.
- **Character n-grams fix word forms** (`exam` now finds Q3/Q6 via shared fragments) but can't link words that aren't
  spelled alike (`training` vs `internship`).
- **FAQ expansion scores perfectly, but that's optimistic.** The phrasings were written after seeing the test queries
  (Q5's include `practical`, `training`, `company`). It shows TF-IDF works once the vocabulary exists. It doesn't show
  how the system would do on new queries.
- **Meaning is still missing.** Even with expansion, "I did not pass my exam" ranks Q3 (register) above Q6 (fail):
  both match only on `exam`, and "did not pass" ≈ "fail" is invisible to TF-IDF.
- With four queries, these numbers show *types* of failure, not reliable accuracy.

## Conclusions (reflection)

- **Why doesn't "practical training" match "internship"?** TF-IDF only matches exact tokens. The query's content words
  don't exist in the FAQ vocabulary, so they're dropped. Stemming and lemmatization only normalise word *forms*
  (`trainings` → `training`); they can't map one word to a different word with the same meaning.
- **How could semantic embeddings help?** Embeddings place words used in similar contexts close together in vector
  space, so `internship` ≈ `practical training` and `fail` ≈ `did not pass`. In effect they learn the synonym list we
  wrote by hand, automatically and for every word. They would still need testing on real student queries, and they
  have no natural "no match" point the way a TF-IDF score of 0 does.
- **Recommended basic design:** TF-IDF with stopword removal, return "no match" instead of a forced top 3, and log
  unmatched queries so their wording can be added to the right FAQ over time.

## Running it

Requires `pandas`, `numpy`, `scikit-learn`, `matplotlib`. Run all cells top to bottom.
