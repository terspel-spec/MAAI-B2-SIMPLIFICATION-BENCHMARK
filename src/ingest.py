import os
import chromadb
from chromadb.utils import embedding_functions
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import DATA_DIR, DB_DIR, CHUNK_SIZE, CHUNK_OVERLAP

def ingest_data():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"Map {DATA_DIR} aangemaakt. Plaats hier je .txt bestanden!")
        return

    # 1. Setup Database
    client = chromadb.PersistentClient(path=DB_DIR)
    ef = embedding_functions.DefaultEmbeddingFunction()
    
    try:
        client.delete_collection("rag_benchmark") # Oude data wissen bij nieuwe ingest
    except:
        pass
    collection = client.create_collection(name="rag_benchmark", embedding_function=ef)

    # 2. Lees bestanden
    print("📂 Documenten lezen...")
    documents = []
    for filename in os.listdir(DATA_DIR):
        if filename.endswith(".txt"):
            path = os.path.join(DATA_DIR, filename)
            with open(path, "r", encoding="utf-8") as f:
                documents.append({"text": f.read(), "source": filename})

    # 3. Splitten en Opslaan
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    
    ids, texts, metas = [], [], []
    for doc in documents:
        chunks = splitter.split_text(doc["text"])
        for i, chunk in enumerate(chunks):
            ids.append(f"{doc['source']}_{i}")
            texts.append(chunk)
            metas.append({"source": doc["source"]})

    if texts:
        collection.add(ids=ids, documents=texts, metadatas=metas)
        print(f"✅ {len(texts)} chunks opgeslagen in database!")
    else:
        print("⚠️ Geen tekstbestanden gevonden in data/raw.")

if __name__ == "__main__":
    ingest_data()
