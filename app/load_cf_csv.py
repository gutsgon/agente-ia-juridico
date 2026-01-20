import pandas as pd
from langchain.schema import Document

def load_constituicao_csv(path: str):
    df = pd.read_csv(path)

    documents = []

    for _, row in df.iterrows():
        content = f"""
Artigo {row['artigo']}
{row['texto']}
"""
        documents.append(
            Document(
                page_content=content.strip(),
                metadata={
                    "artigo": row.get("artigo"),
                    "titulo": row.get("titulo", "CF/88")
                }
            )
        )

    return documents
