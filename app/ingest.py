import os
from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer

PDF_PATH = os.getenv("PDF_PATH", "data/real_estate_pdf/realestate.pdf")
CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "real_estate_docs")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

def chunk_text(text: str, chunk_size: int = 600, overlap: int = 100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += max(1, chunk_size - overlap)
    return chunks

def main():
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF not found at: {PDF_PATH}")

    reader = PdfReader(PDF_PATH)
    embedder = SentenceTransformer(EMBED_MODEL)
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    ids, docs, metas = [], [], []
    for page_idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        for c_idx, chunk in enumerate(chunk_text(text)):
            ids.append(f"p{page_idx}_c{c_idx}")
            docs.append(chunk)
            metas.append({"page": page_idx, "source": os.path.basename(PDF_PATH)})

    if not docs:
        raise RuntimeError("No text extracted from PDF.")

    embeddings = embedder.encode(docs, normalize_embeddings=True).tolist()
    collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
    print(f"Ingested {len(docs)} chunks across {len(reader.pages)} pages into {COLLECTION_NAME}.")

if __name__ == "__main__":
    main()
