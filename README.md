# Naive RAG

A clean, interactive implementation of **Naive Retrieval-Augmented Generation (RAG)** with both a command-line pipeline and a Streamlit web frontend.

## Overview & Pipeline
1. **Document Ingestion & Chunking:** Loads `.txt` or `.md` files and splits normalized text into fixed-size overlapping character chunks (`chunk_size`, `chunk_overlap`).
2. **Vector Indexing:** Builds a TF-IDF vector matrix over the indexed chunks using `scikit-learn`.
3. **Top-$k$ Similarity Retrieval:** Computes cosine similarity between the query vector and chunk vectors to retrieve the top-$k$ most relevant passages.
4. **Grounded Answer Generation:** Generates an answer from retrieved context—using an OpenAI chat model if `OPENAI_API_KEY` is provided, or falling back to a grounded extractive response with `chunk_id` citations and cosine similarity scores.

## Project Structure
```text

naive-rag/
├── .gitignore
├── app.py
├── data/
│   └── notes.txt
├── src/
│   └── naive_rag.py
├── requirements.txt
└── README.md
```
## Setup Instructions



```text

git clone [https://github.com/](https://github.com/)<YOUR_USERNAME>/naive-rag.git
git clone https://github.com/<YOUR_USERNAME>/naive-rag.git
cd naive-rag
python3 -m venv .venv
pip install --upgrade pip
pip install -r requirements.txt

```

## Execution Steps

### Run CLI Pipeline
```bash
python src/naive_rag.py
```

### Run Streamlit Frontend
```bash
streamlit run app.py

Optional: Enable LLM Synthesis
OPENAI_API_KEY is optional—the app runs out of the box with the grounded extractive fallback. To enable LLM synthesis locally:

Bash
export OPENAI_API_KEY="your_api_key_here"
streamlit run app.py
```
