from google.adk.agents import Agent
from google.adk.tools import FunctionTool
from google.adk.models.lite_llm import LiteLlm
from supabase import create_client
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import os

load_dotenv()

supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
embed_model = SentenceTransformer("intfloat/multilingual-e5-base")

# ── Herramienta de búsqueda semántica ──────────────────────────────────────
def search_knowledge_base(query: str, top_k: int = 3) -> str:
    """
    Busca información relevante en la base de conocimiento.
    Úsala cuando necesites responder preguntas con contexto específico.
    
    Args:
        query: La pregunta o tema a buscar
        top_k: Número de resultados a retornar
    
    Returns:
        Contexto relevante encontrado
    """
    embedding = embed_model.encode(query).tolist()
    
    result = supabase.rpc("match_documents", {
        "query_embedding": embedding,
        "match_threshold": 0.5,
        "match_count": top_k
    }).execute()
    
    if not result.data:
        return "No encontré información relevante en la base de conocimiento."
    
    context = "\n\n".join([
        f"[Fragmento {i+1}] {doc['content']}"
        for i, doc in enumerate(result.data)
    ])
    return context

# ── Agente ─────────────────────────────────────────────────────────────────
rag_tool = FunctionTool(func=search_knowledge_base)
openRouter_model = LiteLlm(
    model="openrouter/nvidia/nemotron-3-nano-30b-a3b:free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    api_base="https://openrouter.ai/api/v1"
)


root_agent = Agent(
    name="rag_assistant",
    model=openRouter_model,
    description="Asistente con acceso a base de conocimiento via RAG",
    instruction="""
        Eres un asistente inteligente. Cuando el usuario haga una pregunta:
        1. Usa la herramienta search_knowledge_base para buscar contexto relevante
        2. Responde basándote en el contexto recuperado
        3. Si no hay contexto suficiente, indícalo claramente
        Responde siempre en el idioma del usuario.
    """,
    tools=[rag_tool]
)