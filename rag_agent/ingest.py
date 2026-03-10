from supabase import create_client
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import os

load_dotenv()

supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
model = SentenceTransformer("intfloat/multilingual-e5-base")  # 768 dims, multilingüe

def ingest_documents(docs: list[dict]):
    """docs = [{"content": "...", "metadata": {...}}]"""
    for doc in docs:
        embedding = model.encode(doc["content"]).tolist()
        supabase.table("documents").insert({
            "content": doc["content"],
            "embedding": embedding,
            "metadata": doc.get("metadata", {})
        }).execute()
    print(f"{len(docs)} documentos indexados")

# Ejemplo
if __name__ == "__main__":
    sample_docs = [
        {"content": "Supabase es una alternativa open source a Firebase.", "metadata": {"source": "docs"}},
        {"content": "Google ADK permite construir agentes de IA con herramientas.", "metadata": {"source": "docs"}},
        {"content": "RAG combina recuperación de información con generación de texto.", "metadata": {"source": "docs"}},
    ]
    ingest_documents(sample_docs)