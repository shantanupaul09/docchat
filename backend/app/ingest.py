from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb

# Loads a small embedding model (downloads ~90 MB the first time)
model = SentenceTransformer("all-MiniLM-L6-v2")

# Stores vectors on disk in ./chroma_db
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("docs")


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping pieces so ideas aren't cut in half."""
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def ingest_pdf(path: str, doc_id: str) -> int:
    reader = PdfReader(path)
    chunks, metas = [], []

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for chunk in chunk_text(text):
            chunks.append(chunk)
            metas.append({"doc": doc_id, "page": page_num})

    if not chunks:
        return 0

    embeddings = model.encode(chunks).tolist()
    ids = [f"{doc_id}-{i}" for i in range(len(chunks))]
    collection.upsert(ids=ids, documents=chunks,
                      embeddings=embeddings, metadatas=metas)
    return len(chunks)


def search(question: str, k: int = 3):
    q_emb = model.encode([question]).tolist()
    res = collection.query(query_embeddings=q_emb, n_results=k)
    return list(zip(res["documents"][0], res["metadatas"][0]))