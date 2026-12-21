from pypdf import PdfReader
import json

reader = PdfReader("data/bakery_hygiene_manual.pdf")

chunk_size = 500
overlap = 100
chunks = []

for page_num, page in enumerate(reader.pages):
    text = page.extract_text() or ""

    for start in range(0, len(text), chunk_size - overlap):
        chunk = text[start:start + chunk_size]

        if chunk.strip():
            chunks.append({
                "text": chunk,
                "page": page_num + 1
            })

        if start + chunk_size >= len(text):
            break

with open("data/chunks.jsonl", "w", encoding="utf-8") as f:
    for chunk in chunks:
        f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print("청킹 완료:", len(chunks))