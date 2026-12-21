import chromadb
import json
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

client = chromadb.PersistentClient(path="./mychroma")

collection = client.get_or_create_collection(
    name="bakery",
    metadata={"hnsw:space": "cosine"}
)

with open("data/chunks.jsonl", encoding="utf-8") as f:
    data = [json.loads(line) for line in f]

documents = [item["text"] for item in data]

embeddings = model.encode(documents).tolist()

collection.upsert(
    ids=[str(i) for i in range(len(data))],
    documents=documents,
    embeddings=embeddings,
    metadatas=[
        {"page": item["page"]} for item in data
    ]
)

print("벡터 DB 구축 완료:", collection.count())