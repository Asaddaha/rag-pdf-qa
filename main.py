"""RAG PDF Q&A — ask questions about a PDF (or .txt) and get the most
relevant passages back, ranked by TF-IDF cosine similarity.

This is the retrieval half of RAG (Retrieval-Augmented Generation):
the document is split into chunks, each chunk is scored against your
question with TF-IDF, and the closest chunks are returned with their
page numbers so you can verify the answer in the source.

The TF-IDF ranking is implemented with the Python standard library
only — the single external dependency is pypdf, and only for PDFs.
No API keys needed; everything runs locally.

Usage:
    python main.py document.pdf "What does the document say about X?"
    python main.py notes.txt "your question" --top 3
"""

import argparse
import math
import re
import sys
from collections import Counter

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "to", "in", "on", "at", "for", "with", "by", "from", "as",
    "and", "or", "but", "if", "then", "than", "so", "such", "into",
    "it", "its", "this", "that", "these", "those", "i", "you", "he",
    "she", "we", "they", "what", "which", "who", "whom", "how", "when",
    "where", "why", "do", "does", "did", "have", "has", "had", "can",
    "could", "will", "would", "should", "may", "might", "about",
}


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP_WORDS]


def read_document(path):
    """Return a list of (page_number, text) pairs. Page numbers are
    1-based for PDFs; plain text files are treated as a single page."""
    if path.lower().endswith(".pdf"):
        import os

        if not os.path.exists(path):
            raise FileNotFoundError(path)
        from pypdf import PdfReader

        reader = PdfReader(path)
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append((i, text))
        return pages
    with open(path, encoding="utf-8", errors="ignore") as f:
        return [(1, f.read())]


def chunk_pages(pages, chunk_size=600, overlap=120):
    """Split page text into overlapping chunks, keeping page numbers."""
    chunks = []
    for page_no, text in pages:
        text = " ".join(text.split())
        start = 0
        while start < len(text):
            piece = text[start : start + chunk_size].strip()
            if piece:
                chunks.append((page_no, piece))
            if start + chunk_size >= len(text):
                break
            start += chunk_size - overlap
    return chunks


def tfidf_vectors(token_lists):
    """Build TF-IDF vectors (as dicts) for a list of token lists."""
    n = len(token_lists)
    doc_freq = Counter()
    for tokens in token_lists:
        for word in set(tokens):
            doc_freq[word] += 1
    idf = {w: math.log((1 + n) / (1 + df)) + 1.0 for w, df in doc_freq.items()}

    vectors = []
    for tokens in token_lists:
        counts = Counter(tokens)
        total = max(len(tokens), 1)
        vec = {w: (c / total) * idf.get(w, 0.0) for w, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        vectors.append({w: v / norm for w, v in vec.items()})
    return vectors


def cosine(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(w, 0.0) for w, v in a.items())


def retrieve(chunks, question, top=3):
    """Rank chunks by TF-IDF cosine similarity to the question."""
    token_lists = [tokenize(text) for _, text in chunks] + [tokenize(question)]
    vectors = tfidf_vectors(token_lists)
    query_vec, chunk_vecs = vectors[-1], vectors[:-1]
    scored = [
        (cosine(query_vec, vec), page, text)
        for vec, (page, text) in zip(chunk_vecs, chunks)
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top]


def main():
    parser = argparse.ArgumentParser(description="Ask a question about a PDF or text file.")
    parser.add_argument("document", help="Path to a .pdf or .txt file")
    parser.add_argument("question", help="Your question, in quotes")
    parser.add_argument("--top", type=int, default=3, help="How many passages to return (default 3)")
    args = parser.parse_args()

    try:
        pages = read_document(args.document)
    except FileNotFoundError:
        sys.exit(f"File not found: {args.document}")
    except Exception as exc:  # unreadable / corrupt file
        sys.exit(f"Could not read {args.document}: {exc}")

    chunks = chunk_pages(pages)
    if not chunks:
        sys.exit("No readable text found in the document.")

    results = retrieve(chunks, args.question, top=args.top)
    print(f"\nTop {len(results)} passage(s) for: {args.question}\n")
    for rank, (score, page, text) in enumerate(results, start=1):
        print(f"[{rank}] page {page}  (score {score:.3f})")
        print(text)
        print()


if __name__ == "__main__":
    main()
