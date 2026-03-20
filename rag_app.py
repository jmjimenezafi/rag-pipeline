import streamlit as st
import os
from dotenv import load_dotenv
from document_handler import DocumentHandler
from embedding_handler import EmbeddingHandler
from llm_client import LLMClient
from qdrant_handler import QdrantHandler


ENV_PATH = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(ENV_PATH):
    load_dotenv(ENV_PATH)

st.set_page_config(page_title="RAG Ingestor", page_icon="ðŸ“„", layout="wide")

st.markdown(
        """
        <style>
            .stApp {
                background: radial-gradient(
                    circle at top left,
                    #f5f7ff 0%,
                    #f7fbff 42%,
                    #fcfcfd 100%
                );
            }
            .hero {
                background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
                color: #f8fafc;
                padding: 1.1rem 1.2rem;
                border-radius: 14px;
                margin-bottom: 1rem;
                box-shadow: 0 10px 25px rgba(15, 23, 42, 0.14);
            }
            .hero h1 {
                margin: 0;
                font-size: 1.35rem;
                letter-spacing: 0.2px;
            }
            .hero p {
                margin: 0.35rem 0 0;
                color: #dbeafe;
                font-size: 0.95rem;
            }
            .section-card {
                background: #ffffff;
                border: 1px solid #e5e7eb;
                border-radius: 12px;
                padding: 0.9rem 1rem;
                margin: 0.5rem 0 1rem;
                box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
            }
            .tiny-label {
                color: #475569;
                font-size: 0.85rem;
                margin-top: 0.3rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
)

st.markdown(
        """
        <div class="hero">
            <h1>RAG Ingestor · PDF a Qdrant</h1>
            <p>
                Ingesta documentos, indexa embeddings y consulta
                en formato chat
                sobre tu base vectorial.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
)

st.sidebar.header("Configuracion")
st.sidebar.caption("Si no tienes .env, completa estos campos manualmente.")

openai_key = os.getenv("OPENAI_API_KEY", "")
qdrant_url = os.getenv("QDRANT_URL", "")
qdrant_key = os.getenv("QDRANT_API_KEY", "")

st.sidebar.caption(
    "Las API keys no se muestran en pantalla. "
    "Si existen en .env, se usan automaticamente."
)

manual_openai_key = st.sidebar.text_input(
    "OPENAI_API_KEY",
    value="",
    type="password",
)
manual_qdrant_url = st.sidebar.text_input(
    "QDRANT_URL",
    value=qdrant_url,
)
manual_qdrant_key = st.sidebar.text_input(
    "QDRANT_API_KEY",
    value="",
    type="password",
)

effective_openai_key = manual_openai_key or openai_key
effective_qdrant_url = manual_qdrant_url or qdrant_url
effective_qdrant_key = manual_qdrant_key or qdrant_key

if effective_openai_key:
    os.environ["OPENAI_API_KEY"] = effective_openai_key
if effective_qdrant_url:
    os.environ["QDRANT_URL"] = effective_qdrant_url
if effective_qdrant_key:
    os.environ["QDRANT_API_KEY"] = effective_qdrant_key

status_col_1, status_col_2, status_col_3 = st.columns(3)
with status_col_1:
    st.metric("OpenAI", "OK" if effective_openai_key else "Falta")
with status_col_2:
    st.metric("Qdrant URL", "OK" if effective_qdrant_url else "Falta")
with status_col_3:
    st.metric("Qdrant API", "OK" if effective_qdrant_key else "Falta")


def has_required_credentials():
    required = ["OPENAI_API_KEY", "QDRANT_URL", "QDRANT_API_KEY"]
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        st.error(
            "Faltan credenciales/configuracion: " + ", ".join(missing)
        )
        return False
    return True


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


st.markdown("## 1) Ingesta de Documentos")
st.markdown(
    (
        "<div class='section-card'><div class='tiny-label'>"
        "Sube uno o varios PDF y pulsa el boton para indexarlos en Qdrant."
        "</div></div>"
    ),
    unsafe_allow_html=True,
)

documents = st.file_uploader(
    "Sube tus documentos PDF aqui",
    type=["pdf"],
    accept_multiple_files=True,
)

if st.button("Procesar y subir embeddings", type="primary"):
    if not has_required_credentials():
        st.stop()

    if not documents:
        st.warning("Primero sube al menos un archivo PDF.")
    else:
        document_handler = DocumentHandler(max_words=200, overlap_words=5)
        embedding_handler = EmbeddingHandler()

        # Reuse existing handler method for upload feedback.
        document_handler.upload_documents(documents, documents=documents)

        files_progress = st.progress(0, text="Procesando PDFs...")
        all_chunks = []
        next_chunk_id = 0
        total_files = len(documents)

        with st.spinner("Extrayendo Markdown y creando chunks..."):
            for file_index, file in enumerate(documents, 1):
                markdown_text = document_handler.obtain_text_from_pdf(file)
                file_chunks = document_handler.chunk_markdown(markdown_text)

                for _, chunk_text, chunk_title in file_chunks:
                    merged_title = (
                        f"{file.name} | {chunk_title}"
                        if chunk_title
                        else file.name
                    )
                    all_chunks.append([
                        next_chunk_id,
                        chunk_text,
                        merged_title,
                    ])
                    next_chunk_id += 1

                files_progress.progress(
                    file_index / total_files,
                    text=f"Archivo {file_index}/{total_files}: {file.name}",
                )

        if not all_chunks:
            st.error("No se pudieron generar chunks desde los PDFs subidos.")
        else:
            embed_progress = st.progress(
                0,
                text="Subiendo embeddings a Qdrant...",
            )

            def on_embed_progress(done, total):
                ratio = done / total if total else 1.0
                embed_progress.progress(
                    ratio,
                    text=f"Embeddings y upsert: {done}/{total}",
                )

            with st.spinner("Generando embeddings y subiendo a Qdrant..."):
                uploaded = embedding_handler.upload_chunks_to_qdrant(
                    all_chunks,
                    batch_size=32,
                    progress_callback=on_embed_progress,
                )

            st.success(f"Listo: {uploaded} chunks subidos a Qdrant.")
            st.caption(
                f"Archivos procesados: {len(documents)} | "
                f"Chunks generados: {len(all_chunks)}"
            )

st.divider()
st.markdown("## 2) Chat con tu RAG")
st.markdown(
    (
        "<div class='section-card'><div class='tiny-label'>"
        "Escribe una pregunta y el sistema recuperara contexto de Qdrant "
        "antes de responder con el LLM."
        "</div></div>"
    ),
    unsafe_allow_html=True,
)

chat_col_1, chat_col_2 = st.columns([4, 1])
with chat_col_1:
    st.caption("Haz preguntas sobre la base ya indexada en Qdrant.")
with chat_col_2:
    if st.button("Limpiar chat"):
        st.session_state.chat_history = []
        st.rerun()

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

query = st.chat_input("Escribe tu pregunta...")

if query:
    if not has_required_credentials():
        st.stop()

    st.session_state.chat_history.append(
        {"role": "user", "content": query}
    )
    with st.chat_message("user"):
        st.markdown(query)

    qdrant_handler = QdrantHandler()
    llm_client = LLMClient()

    with st.chat_message("assistant"):
        with st.spinner("Buscando contexto en Qdrant..."):
            hits = qdrant_handler.search(query_text=query, top_k=5)

        chunks = []
        for hit in hits:
            payload = hit.payload or {}
            chunk_id = payload.get("chunk_id", hit.id)
            chunk_text = payload.get("text", "")
            chunk_title = payload.get("title", "")
            chunks.append([chunk_id, chunk_text, chunk_title])

        if not chunks:
            answer = "No se encontraron chunks relevantes en Qdrant."
            st.info(answer)
        else:
            with st.spinner("Generando respuesta con LLM..."):
                answer = llm_client.ask(query, chunks)
            st.markdown(answer)

    st.session_state.chat_history.append(
        {"role": "assistant", "content": answer}
    )
