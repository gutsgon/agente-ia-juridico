from langchain_community.llms import Ollama
from langchain_chroma import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain.chains import RetrievalQA
import os

ollama_url = os.getenv("OLLAMA_BASE_URL")

llm = Ollama(
    model="gemma3:4b",
    base_url=ollama_url,
    temperature=0
)

embeddings = OllamaEmbeddings(
    model="bge-m3",
    base_url=ollama_url
)

db = Chroma(
    persist_directory="db",
    embedding_function=embeddings
)

with open("prompt.txt", encoding="utf-8") as f:
    system_prompt = f.read()

qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=db.as_retriever(search_kwargs={"k": 4}),
    chain_type_kwargs={"prompt": system_prompt}
)

print("⚖️ Agente Constitucional iniciado\n")

while True:
    pergunta = input(">>> ")

    if pergunta.lower() in ["exit", "sair"]:
        break

    resposta = qa.run(pergunta)
    print("\n📜 Fundamentação Constitucional:\n")
    print(resposta)
    print("\n---------------------------\n")