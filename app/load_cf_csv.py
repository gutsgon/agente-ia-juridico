import pandas as pd
from langchain_core.documents import Document

def load_constituicao_csv(path: str):
    df = pd.read_csv(path)

    docs = []
    for _, row in df.iterrows():
        texto = str(row["texto"]).strip()
        if not texto:
            continue

        metadata = {
            "artigo": row.get("artigo", ""),
            "origem": "CF/88"
        }

        docs.append(
            Document(
                page_content=texto,
                metadata=metadata
            )
        )

    return docs
