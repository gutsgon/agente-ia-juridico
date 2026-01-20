from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from load_cf_csv import load_constituicao_csv
import os

os.makedirs("db", exist_ok=True)

docs = load_constituicao_csv("data/constituicao.csv")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50
)

chunks = splitter.split_documents(docs)

embeddings = OllamaEmbeddings(
    model="bge-m3",
    base_url=os.getenv("OLLAMA_BASE_URL")
)

db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="db"
)

db.persist()

print("✅ Constituição Federal indexada e persistida")
