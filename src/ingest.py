import os
import chromadb
from chromadb.utils import embedding_functions
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import DATA_DIR, DB_DIR, CHUNK_SIZE, CHUNK_OVERLAP


def extract_text_from_markdown(file_path):
    """Extract text from Markdown file"""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        # Try with different encoding
        try:
            with open(file_path, "r", encoding="latin-1") as f:
                return f.read()
        except Exception as e:
            print(f"⚠️ Error reading Markdown {file_path}: {e}")
            return ""
    except Exception as e:
        print(f"⚠️ Error reading Markdown {file_path}: {e}")
        return ""


def extract_text_from_pdf(file_path):
    """Extract text from PDF file"""
    try:
        from pypdf import PdfReader
        text = ""
        reader = PdfReader(file_path)
        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text += f"\n[Page {page_num + 1}]\n{page_text}\n"
        return text
    except Exception as e:
        print(f"⚠️ Error reading PDF {file_path}: {e}")
        return ""


def extract_text_from_docx(file_path):
    """Extract text from Word document (.docx)"""
    try:
        from docx import Document
        doc = Document(file_path)
        text = ""
        for para in doc.paragraphs:
            if para.text.strip():
                text += para.text + "\n"
        # Also extract text from tables
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        text += cell.text + " | "
                text += "\n"
        return text
    except Exception as e:
        print(f"⚠️ Error reading DOCX {file_path}: {e}")
        return ""


def extract_text_from_txt(file_path):
    """Extract text from plain text file"""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        # Try with different encoding
        try:
            with open(file_path, "r", encoding="latin-1") as f:
                return f.read()
        except Exception as e:
            print(f"⚠️ Error reading TXT {file_path}: {e}")
            return ""
    except Exception as e:
        print(f"⚠️ Error reading TXT {file_path}: {e}")
        return ""


def load_document(file_path):
    """
    Load a document and extract text based on file type.
    Supports: .txt, .pdf, .docx, .md (markdown)
    """
    filename = os.path.basename(file_path)
    file_ext = os.path.splitext(filename)[1].lower()
    
    text = ""
    
    if file_ext == ".txt":
        text = extract_text_from_txt(file_path)
    elif file_ext == ".pdf":
        print(f"📄 Reading PDF: {filename}")
        text = extract_text_from_pdf(file_path)
    elif file_ext == ".docx":
        print(f"📋 Reading DOCX: {filename}")
        text = extract_text_from_docx(file_path)
    elif file_ext == ".md":
        print(f"📝 Reading Markdown: {filename}")
        text = extract_text_from_markdown(file_path)
    else:
        print(f"⚠️ Unsupported file format: {filename}")
        return None
    
    if text.strip():
        return {"text": text, "source": filename}
    else:
        print(f"⚠️ No text extracted from {filename}")
        return None


def ingest_data(fresh=True):
    """
    Ingest documents from data/raw/ and data/markdown/ into ChromaDB.
    Supports: .txt, .pdf, .docx, .md (markdown)
    
    Args:
        fresh (bool): If True, delete existing collection and rebuild. Default True.
    """
    # Ensure directories exist
    for dir_path in [DATA_DIR, os.path.join(os.path.dirname(DATA_DIR), "markdown")]:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
            print(f"📁 Created {dir_path}")
    
    # 1. Setup Database
    print(f"🔗 Connecting to ChromaDB at {DB_DIR}...")
    client = chromadb.PersistentClient(path=DB_DIR)
    ef = embedding_functions.DefaultEmbeddingFunction()
    
    # Delete old collection if fresh=True
    if fresh:
        try:
            client.delete_collection("rag_benchmark")
            print("🔄 Cleared existing vector database")
        except:
            pass
    
    collection = client.get_or_create_collection(name="rag_benchmark", embedding_function=ef)

    # 2. Load documents from both directories
    print(f"📂 Loading documents from data sources...")
    documents = []
    supported_extensions = (".txt", ".pdf", ".docx", ".md")
    
    # Scan data/raw/
    if os.path.exists(DATA_DIR):
        print(f"  📂 Scanning {DATA_DIR}...")
        for filename in os.listdir(DATA_DIR):
            if filename.lower().endswith(supported_extensions):
                file_path = os.path.join(DATA_DIR, filename)
                doc = load_document(file_path)
                if doc:
                    documents.append(doc)
    
    # Scan data/markdown/
    markdown_dir = os.path.join(os.path.dirname(DATA_DIR), "markdown")
    if os.path.exists(markdown_dir):
        print(f"  📂 Scanning {markdown_dir}...")
        for filename in os.listdir(markdown_dir):
            if filename.lower().endswith(supported_extensions):
                file_path = os.path.join(markdown_dir, filename)
                doc = load_document(file_path)
                if doc:
                    documents.append(doc)
    
    if not documents:
        print("⚠️ No supported documents found")
        print(f"   Place files in:")
        print(f"     - {DATA_DIR}")
        print(f"     - {markdown_dir}")
        print(f"   Supported formats: .txt, .pdf, .docx, .md")
        return

    # 3. Splitten en Opslaan
    print(f"✂️ Splitting {len(documents)} documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, 
        chunk_overlap=CHUNK_OVERLAP
    )
    
    ids, texts, metas = [], [], []
    total_chunks = 0
    
    for doc in documents:
        chunks = splitter.split_text(doc["text"])
        for i, chunk in enumerate(chunks):
            ids.append(f"{doc['source']}_{i}")
            texts.append(chunk)
            metas.append({"source": doc["source"]})
            total_chunks += 1

    if texts:
        print(f"📦 Storing {total_chunks} chunks in ChromaDB...")
        collection.add(ids=ids, documents=texts, metadatas=metas)
        print(f"✅ Successfully ingested {len(documents)} documents ({total_chunks} chunks)!")
    else:
        print("❌ No chunks created from documents")


if __name__ == "__main__":
    ingest_data(fresh=True)

