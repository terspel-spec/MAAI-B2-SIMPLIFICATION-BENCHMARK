import os
from dotenv import load_dotenv

# Disable ChromaDB telemetry to avoid PostHog capture errors
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
DB_DIR = os.path.join(BASE_DIR, "data", "vectordb")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "output")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

MODELS = {
    "fietje": {
        "name": "fietje2b",         # De naam die je bij 'ollama create' gebruikt
        "type": "local",
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama"         # Dummy key, vereist door de library
    },
    "leesplank": {
        "name": "leesplank3b",      # De naam die je bij 'ollama create' gebruikt
        "type": "local",
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama"
    },
    "chatgpt": {
        "name": "gpt-5.2",          # Latest GPT-5.2
        "type": "cloud",
        "base_url": None,           # Gebruikt standaard OpenAI URL
        "api_key": os.getenv("OPENAI_API_KEY")
    }
}
