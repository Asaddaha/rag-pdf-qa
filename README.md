# RAG PDF Q&A

Ask questions about a PDF (or text file) and get the most relevant passages back, with page numbers — the retrieval half of **RAG (Retrieval-Augmented Generation)**, running fully locally with no API keys.

## How it works

1. The document is read page by page and split into overlapping text chunks.
2. Each chunk is scored with TF-IDF (implemented with the Python standard library).
3. Your question is scored the same way, and chunks are ranked by cosine similarity.
4. The top passages are printed with their page numbers, so every answer can be checked against the source.

In a full RAG system, these retrieved passages are passed to an LLM as context to generate a cited answer. This project keeps the retrieval step standalone so it runs anywhere, offline.

## Tech used

- Python (standard library TF-IDF + cosine similarity)
- [pypdf](https://pypi.org/project/pypdf/) — PDF text extraction (only needed for PDF input)

## How to run

```bash
pip install -r requirements.txt
python main.py document.pdf "What does this document say about pricing?"
python main.py sample.txt "How does RAG work?" --top 2
```

## Example output

```
Top 2 passage(s) for: How does RAG work?

[1] page 1  (score 0.055)
Retrieval-Augmented Generation, or RAG, is a technique that lets a
language model answer questions using your own documents ...
```

## Related

- 30-second explainer of RAG: [TikTok @tensoricaisolutions](https://www.tiktok.com/@tensoricaisolutions/video/7712873381619633428)
- More daily AI skills videos: [@tensoricaisolutions](https://www.tiktok.com/@tensoricaisolutions)
