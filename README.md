# NLP Exercises

My notebooks from the NLP course (SRH, semester two). It's a learning repo: each notebook is one exercise, going
from regex and stemming up to transformers, retrieval and a small RAG chatbot. Most notebooks are saved with their
outputs, so you can read the results on GitHub without running anything.

All notebooks are in [`basic_exercises/`](basic_exercises/).

## What's in here

### 1. Text preprocessing

| Notebook | What it covers |
|---|---|
| [regex-stemming.ipynb](basic_exercises/regex-stemming.ipynb) | Regular expressions, stemming and lemmatization with NLTK |
| [lemma.ipynb](basic_exercises/lemma.ipynb) | WordNet lemmatizer |
| [clean_whatsapp_chat.ipynb](basic_exercises/clean_whatsapp_chat.ipynb) | Cleaning a WhatsApp chat export: regex → tokens → stems → lemmas |
| [spacy_exercise.ipynb](basic_exercises/spacy_exercise.ipynb) | spaCy: tokens, POS tags, lemmas, dependencies, NER |
| [nlp_stringsimilarity.ipynb](basic_exercises/nlp_stringsimilarity.ipynb) | Hamming and Levenshtein distance |

### 2. Text representation (BoW, TF-IDF, word embeddings)

| Notebook | What it covers |
|---|---|
| [job_alert_police.ipynb](basic_exercises/job_alert_police.ipynb) | Flagging suspicious job ads with TF-IDF ([findings](basic_exercises/README_job_alert_police.md)) |
| [faq_search.ipynb](basic_exercises/faq_search.ipynb) | A university FAQ search engine with TF-IDF ([findings](basic_exercises/README_faq_search.md)) |
| [job_match_similarity.ipynb](basic_exercises/job_match_similarity.ipynb) | Matching applicants to jobs with CountVectorizer / TF-IDF |
| [Word2Vec.ipynb](basic_exercises/Word2Vec.ipynb) | Word2Vec vs FastText vs GloVe |
| [TextRepresentation.ipynb](basic_exercises/TextRepresentation.ipynb) | Talent matching: TF-IDF vs Word2Vec vs GloVe vs FastText ([findings](basic_exercises/README.md)) |

### 3. Neural networks (Keras)

| Notebook | What it covers |
|---|---|
| [RNN_Keras.ipynb](basic_exercises/RNN_Keras.ipynb) | Sentiment classification with a simple RNN |
| [LSTM_Keras.ipynb](basic_exercises/LSTM_Keras.ipynb) | The same task with an LSTM |
| [RNN_Keras_Translation_Simple.ipynb](basic_exercises/RNN_Keras_Translation_Simple.ipynb) | English → German translation, simple RNN |
| [RNN_Keras_Translation.ipynb](basic_exercises/RNN_Keras_Translation.ipynb) | English → German translation, encoder-decoder |

### 4. Transformers

| Notebook | What it covers |
|---|---|
| [transformer.ipynb](basic_exercises/transformer.ipynb) | Building a transformer encoder block on top of MiniLM embeddings |
| [movies_bert.ipynb](basic_exercises/movies_bert.ipynb) | Movie review sentiment with BERT ([findings](basic_exercises/README_movies_bert.md)) |
| [gen.ipynb](basic_exercises/gen.ipynb) | Next-word generation with a small GPT-style block ([findings](basic_exercises/README_gen.md)) |
| [new.ipynb](basic_exercises/new.ipynb) | Text generation with a Hugging Face pipeline (Qwen2.5) |
| [chatbot.ipynb](basic_exercises/chatbot.ipynb) | A small chatbot with Qwen2.5-0.5B-Instruct |

### 5. Retrieval and RAG

| Notebook | What it covers |
|---|---|
| [BM25.ipynb](basic_exercises/BM25.ipynb) | Keyword search with BM25 |
| [DenseRetrieval.ipynb](basic_exercises/DenseRetrieval.ipynb) | Dense retrieval with sentence embeddings vs BM25 |
| [HybridRetrieval.ipynb](basic_exercises/HybridRetrieval.ipynb) | Combining BM25 and dense scores ([findings](basic_exercises/README_retrieval.md)) |
| [rag_chatbot.ipynb](basic_exercises/rag_chatbot.ipynb) | A RAG chatbot with ChromaDB + FLAN-T5 |

## Setup

Python 3.12 is recommended (TensorFlow can be slow to support the newest Python versions).

```bash
git clone <this-repo-url>
cd nlp

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m ipykernel install --user --name nlp --display-name "Python (nlp)"

jupyter notebook
```

Some things get downloaded the first time a notebook runs:

- **NLTK data** (stopwords, punkt, wordnet): the notebooks call `nltk.download(...)` themselves.
- **Hugging Face models** (`all-MiniLM-L6-v2`, Qwen2.5, FLAN-T5): downloaded automatically. `chatbot.ipynb`
  asks for a Hugging Face token; it's typed in at runtime and never saved in the notebook.
- **Gensim embeddings** (`word2vec-google-news-300` is ~1.6 GB, GloVe is smaller): downloaded by `gensim.downloader`.
- **FastText** (`TextRepresentation.ipynb`): needs Facebook's `cc.en.300.bin` (~7 GB) in
  `~/gensim-data/fasttext-cc-en-300/`. Get it from [fasttext.cc](https://fasttext.cc/docs/en/crawl-vectors.html).

## Data that isn't in the repo

- The retrieval notebooks read a PDF (`PEGASUS and Mistral 7B.pdf`) from two folders above the notebooks. It isn't
  committed; put your own PDF there and change the path to try them.
- `clean_whatsapp_chat.ipynb` reads `data/raw/chat.txt`, which is a private chat export, so `data/` is ignored.
  Export any WhatsApp chat (without media) to that path to run it. Its outputs are cleared on purpose, because they
  showed people's names and phone numbers.

## Notes

- Results and my takeaways for the bigger exercises are in the `README_*.md` files inside `basic_exercises/`.
- These are learning notebooks, not production code: the datasets are tiny on purpose and some experiments
  deliberately show where a method breaks.
