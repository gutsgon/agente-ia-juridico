import os
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_core.prompts import PromptTemplate

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")

# LLM
llm = OllamaLLM(
    model="gemma3:4b",
    base_url=OLLAMA_URL,
    temperature=0
)

# Embeddings
embeddings = OllamaEmbeddings(
    model="bge-m3",
    base_url=OLLAMA_URL
)

# Vector DB
db = Chroma(
    persist_directory="db",
    embedding_function=embeddings
)

retriever = db.as_retriever(search_kwargs={"k": 2})

with open("prompt.txt", encoding="utf-8") as f:
    system_prompt = f.read()

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=f"""{system_prompt}

Contexto constitucional:
{{context}}

Pergunta:
{{question}}

Resposta fundamentada:"""
)

print("⚖️ Agente Constitucional – Núcleo de Apoio à Vara Cível")
print("Digite 'sair' para encerrar.\n")

while True:
    pergunta = input(">>> ")

    if pergunta.lower() in ["sair", "exit"]:
        break

    docs = retriever.invoke(pergunta)
    context = "\n\n".join(d.page_content for d in docs)

    final_prompt = prompt.format(
        context=context,
        question=pergunta
    )

    resposta = llm.invoke(final_prompt)

    print("\n📜 Fundamentação Constitucional:\n")
    print(resposta)
    print("\n" + "-" * 40 + "\n")
