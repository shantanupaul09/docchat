from app.ingest import ingest_pdf, search

count = ingest_pdf("uploads/test.pdf", "test")
print(f"Stored {count} chunks\n")

while True:
    q = input("Ask something (or 'q' to quit): ")
    if q == "q":
        break
    for text, meta in search(q):
        print(f"\n--- Page {meta['page']} ---")
        print(text[:300])
    print()