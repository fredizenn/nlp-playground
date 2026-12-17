# Job Alert Police: Detecting Suspicious Job Ads with TF-IDF

**Notebook:** [job_alert_police.ipynb](job_alert_police.ipynb) · Exercise 1, Module 2 & 3 NLP Challenge

## The problem

We have six job ads: three ordinary data/AI roles and three that look like scams ("Earn 5000 euros weekly without any
experience", "Work from home and earn unlimited money", "Guaranteed income!"). The tasks are to clean the text, extract
the five highest-scoring TF-IDF terms per ad, and use pairwise cosine similarity to flag the suspicious ones.

The real question behind the exercise is whether word-overlap statistics can detect fraud.

## What was done

1. **Cleaning.** Lowercased the text, replaced punctuation with spaces, collapsed whitespace. Digits were kept on
   purpose, because `5000` (a money amount) is a possible red flag.
2. **TF-IDF + top-5 terms.** Removed English stopwords, then listed each ad's five highest-weighted terms, along with
   how many terms are tied at the top score.
3. **Cosine similarity + flagging.** Built the 6×6 similarity matrix, listed the shared words behind every non-zero
   pair, and flagged ads using an **isolation score**: an ad's average similarity to all other ads. If the score is
   below a threshold (τ = 0.05), the ad is flagged.
4. **Stress test.** Re-ran the same rule under four preprocessing setups (with or without stopwords, with or without
   Porter stemming) and five thresholds (0.03–0.07), and measured the gap between the two groups.

The legit/suspicious labels are our own judgement and are used **only to evaluate** the flags, never as input.

## Why it was done this way

- **Why an isolation score instead of a "scam cluster"?** The scam ads share almost no words with each other (Ad6
  shares none with any ad), so they don't form a group. What they have in common is that they don't look like the
  real ads, so we flag ads that are unlike the rest.
- **Why the stress test?** A flag that changes when you switch a minor preprocessing option is a flag you can't trust.
  With only six documents, one run of one setup proves very little.
- **Why show tied terms?** To make clear when a "top 5" ranking actually means something and when it's just sort order.

## Results

**Top-5 terms are mostly ties.** In a six-ad corpus nearly every word appears once in one ad, so within an ad those
words get identical scores (about 0.4). The "top 5" is mostly alphabetical tie-breaking. Only shared words (`data`,
`experience`, `learning`, `earn`) score lower.

**Whether the flag works depends on preprocessing:**

| Pipeline | Flagged at τ = 0.05 | Scams caught | False alarms | Gap between groups |
|---|---|---|---|---|
| raw | Ad2, Ad4, Ad6 | 3/3 | 0 | +0.014 |
| stopwords removed | Ad4, Ad5, Ad6 | 2/3 | 1 (Ad5) | −0.032 |
| stemmed | Ad2, Ad4, Ad6 | 3/3 | 0 | +0.005 |
| stemmed + stopwords | Ad4, Ad5, Ad6 | 2/3 | 1 (Ad5) | −0.039 |

A negative gap means **no threshold** can separate scams from real ads.

**Main findings:**

- **When the rule works, it's detecting writing style, not fraud.** It only works when stopwords are kept. The real
  ads are full recruiting sentences that share `with`, `and`, `experience`; the scams are short fragments. A scam
  written in proper recruiting prose would pass.
- **The margins are tiny.** At best, the groups are 0.014 cosine apart. With stemming, the rule only works for
  thresholds between about 0.049 and 0.054.
- **Removing stopwords costs both ways.** scikit-learn's stopword list deletes `no`, `without` and `any`, so
  "No qualifications required" loses its negation. Ad5 (Data Analyst: SQL, Tableau, Power BI) uses niche
  vocabulary and gets flagged as a false alarm.
- **Stemming links the scams through one word.** `earning` → `earn` connects Ad6 to Ad2 and Ad4. But each scam–scam
  link rests on that single shared word, at about the same similarity as Ad1–Ad2, a legit/scam pair that only shares
  `experience`.

## Conclusions (reflection)

- **Can TF-IDF prove an ad is fraudulent?** No. It measures word usage relative to the other ads in the batch, not
  whether an offer is real. At most it can rank ads for a human to review. Real detection also needs signals that aren't
  in the text: verified employer, salary versus market rate, contact channel, requests for upfront payment, and labelled
  scam examples to train on.
- **How could real ads be falsely flagged?** Niche vocabulary (as with Ad5), very short ads, a different batch of other
  ads (IDF and isolation are batch-relative), negation lost to stopword removal, and legitimate sales or commission
  roles that mention earnings.
- **Better use of similarity:** detecting near-duplicates, i.e. re-posts of an ad already confirmed as a scam, and
  serving as one feature in a supervised classifier.

## Running it

Requires `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `nltk` (Porter stemmer only; no data download needed).
Run all cells top to bottom.
