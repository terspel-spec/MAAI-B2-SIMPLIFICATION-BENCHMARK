import os
from openai import OpenAI
import chromadb
from chromadb.utils import embedding_functions
from src.config import MODELS, DB_DIR

class RAGGenerator:
    def __init__(self, model_key):
        if model_key not in MODELS:
            raise ValueError(f"Model '{model_key}' niet gevonden in config.")
            
        self.config = MODELS[model_key]
        self.model_name = self.config["name"]
        
        # Initialiseer de client (Lokaal of Cloud)
        self.request_timeout = float(os.getenv("REQUEST_TIMEOUT", "60"))

        if self.config["type"] == "local":
            print(f"Verbinden met lokaal model: {self.model_name}...")
            self.client = OpenAI(
                base_url=self.config["base_url"],
                api_key=self.config["api_key"]
            )
        else:
            print(f"Verbinden met cloud model: {self.model_name}...")
            self.client = OpenAI(
                api_key=self.config["api_key"]
            )
        
        # Connectie met de vector database (voor RAG)
        self.db_client = chromadb.PersistentClient(path=DB_DIR)
        ef = embedding_functions.DefaultEmbeddingFunction()
        try:
            self.collection = self.db_client.get_collection("rag_benchmark", embedding_function=ef)
        except:
            print("Waarschuwing: Geen vector database gevonden. Run eerst ingest.py!")
            self.collection = None

    def retrieve(self, query, n_results=3):
        """Haalt relevante context op."""
        if not self.collection:
            return ""
        
        results = self.collection.query(query_texts=[query], n_results=n_results)
        if results['documents']:
             return "\n\n".join(results['documents'][0])
        return ""

    def generate(self, prompt, use_rag=True):
        context = ""
        system_msg = "Je bent een assistent die teksten herschrijft naar begrijpelijk Nederlands (B1 niveau)."

        if use_rag and not self.collection:
            raise RuntimeError("RAG requested but no vector database found. Run ingest.py first.")

        if use_rag and self.collection:
            context = self.retrieve(prompt)
            system_msg += f"\nGebruik de volgende achtergrondinformatie indien relevant:\n{context}"

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": f"Herschrijf deze tekst: {prompt}"}
                ],
                temperature=0.1, # Laag houden voor consistentie
                timeout=self.request_timeout
            )
            return {
                "response": response.choices[0].message.content,
                "context_used": context if use_rag else "N/A"
            }
        except Exception as e:
            return {"response": f"ERROR: {str(e)}", "context_used": "N/A"}
