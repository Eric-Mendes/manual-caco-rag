import streamlit as st
import os
import torch
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank

# Configurações
DB_PATH = "./chroma_db"
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
LLM_MODEL = "llama3.1" # O usuário precisa ter este modelo no Ollama

st.set_page_config(page_title="Manual Técnico AI", layout="wide")

st.title("🤖 Assistente do Manual (Local)")

# --- VERIFICAÇÃO INICIAL ---
if not os.path.exists(DB_PATH):
    st.error("⚠️ Banco de dados não encontrado!")
    st.info("Por favor, rode o script de ingestão primeiro:\n\n `python src/ingest.py`")
    st.stop()

# Lógica de Detecção Inteligente
def get_device():
    if torch.cuda.is_available():
        return "cuda"  # NVIDIA
    elif torch.backends.mps.is_available():
        return "mps"   # Apple Silicon (M1/M2/M3)
    else:
        return "cpu"   # Padrão

# --- CARREGAMENTO (CACHED) ---
@st.cache_resource
def load_resources():
    # 1. Embeddings e Banco (Igual)
    # Nota: Mantenha o embedding forte (E5-large ou Serafim)
    device = get_device()
    encode_kwargs = {'normalize_embeddings': True}

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={"device": device}, encode_kwargs=encode_kwargs)
    db = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    
    # 2. Configurar FlashRank (A MUDANÇA ESTÁ AQUI)
    # Usamos o modelo 'ms-marco-MultiBERT-L-12' que suporta Português
    compressor = FlashrankRerank(model="ms-marco-MultiBERT-L-12")
    
    # 3. Retriever Base (Pega 20, FlashRank filtra para 5)
    base_retriever = db.as_retriever(search_kwargs={"k": 20})
    
    # 4. Combinar
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor, 
        base_retriever=base_retriever
    )
    
    return compression_retriever

vector_db = load_resources()
retriever = vector_db

# --- LLM ---
llm = ChatOllama(model=LLM_MODEL)

# Prompt
template = """
Você é um estudante experiente da Universidade Estadual de Campinas, além de um administrador no campus responsável por este manual.
Responda à pergunta baseada APENAS no contexto abaixo.
Se a resposta não estiver no manual, diga "Não encontrei essa informação no manual".
Se a pergunta for relacionado a atividades ilegais, diga "Não posso ajudar com isso".
Se a pergunta for um agradecimento, responda educadamente com "É um prazer ajudar!".

Contexto:
{context}

Pergunta:
{question}
"""
prompt = ChatPromptTemplate.from_template(template)

def format_docs(docs):
    return "\n\n".join([d.page_content for d in docs])

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# --- INTERFACE DE CHAT ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if query := st.chat_input("Pergunte ao manual..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Processando..."):
            # 1. Recuperar fontes para mostrar na UI
            docs = retriever.invoke(query)
            
            # 2. Gerar resposta
            response_placeholder = st.empty()
            full_response = ""
            
            # Streaming
            for chunk in chain.stream(query):
                full_response += chunk
                response_placeholder.markdown(full_response + "▌")
            response_placeholder.markdown(full_response)
            
            # 3. Mostrar fontes (Expander)
            with st.expander("📚 Fontes Consultadas"):
                for doc in docs:
                    st.caption(f"Arquivo: `{doc.metadata['source']}`")
                    st.latex(doc.page_content) # Renderiza LaTeX bonito
                    st.divider()

    st.session_state.messages.append({"role": "assistant", "content": full_response})