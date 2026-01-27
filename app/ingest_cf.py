import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from load_cf_csv import load_constituicao_csv

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")

os.makedirs("db", exist_ok=True)

print("📥 Carregando Constituição Federal...")
docs = load_constituicao_csv("data/constituicao.csv")

print(f"📄 Documentos carregados: {len(docs)}")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

chunks = splitter.split_documents(docs)
print(f"✂️ Chunks gerados: {len(chunks)}")

embeddings = OllamaEmbeddings(
    model="bge-m3",
    base_url=OLLAMA_URL
)

db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="db"
)

print("✅ Constituição Federal indexada e persistida com sucesso.")
