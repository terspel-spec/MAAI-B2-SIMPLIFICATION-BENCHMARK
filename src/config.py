import os
from dotenv import load_dotenv

# Laad de API key uit .env
load_dotenv()

# Paden instellen
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
DB_DIR = os.path.join(BASE_DIR, "data", "vectordb")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "output")

# RAG Instellingen
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# --- MODEL DEFINITIES ---
MODELS = {
    # Lokaal Model 1: Fietje (via Ollama)
    "fietje": {
        "name": "fietje2b",         # De naam die je bij 'ollama create' gebruikt
        "type": "local",
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama"         # Dummy key, vereist door de library
    },
    # Lokaal Model 2: Leesplank (via Ollama)
    "leesplank": {
        "name": "leesplank3b",      # De naam die je bij 'ollama create' gebruikt
        "type": "local",
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama"
    },
    # Cloud Model: ChatGPT (via OpenAI)
    "chatgpt": {
        "name": "gpt-4o-mini",      # Goedkoop, snel en slim
        "type": "cloud",
        "base_url": None,           # Gebruikt standaard OpenAI URL
        "api_key": os.getenv("OPENAI_API_KEY")
    }
}
