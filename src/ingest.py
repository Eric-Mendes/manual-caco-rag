import glob
import os
import shutil
import torch
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import LatexTextSplitter
from langchain_core.documents import Document

# --- CONFIGURAÇÕES ---
DATA_PATH = "./manual"
DB_PATH = "./chroma_db"
MODEL_NAME = "intfloat/multilingual-e5-large"

# Lógica de Detecção Inteligente
def get_device():
    if torch.cuda.is_available():
        return "cuda"  # NVIDIA
    elif torch.backends.mps.is_available():
        return "mps"   # Apple Silicon (M1/M2/M3)
    else:
        return "cpu"   # Padrão
    
def main():
    # 1. Limpar banco anterior se existir (para garantir atualização)
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)

    print(f"📥 Lendo arquivos .tex de {DATA_PATH}...")
    documents = []
    
    # Splitter inteligente para LaTeX
    splitter = LatexTextSplitter(chunk_size=400, chunk_overlap=50)

    latex_files = glob.glob(DATA_PATH + "/**/*.tex", recursive=True)
    
    # 2. Iterar e processar
    for file in latex_files:    
        filename = os.path.basename(file)
        
        if filename == "main.tex":
            continue

        if filename.endswith(".tex"):
            filepath = file
            topic_name = filename.replace(".tex", "").replace("_", " ").title()
            
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
            
            # Header Injection para contexto
            content_tagged = f"Fonte: {topic_name}\n\n{content}"
            
            chunks = splitter.create_documents([content_tagged])
            
            # Adicionar metadados
            for chunk in chunks:
                chunk.metadata = {"source": filename, "topic": topic_name}
            
            documents.extend(chunks)
            print(f"   - {filename}: {len(chunks)} chunks")

    # 3. Criar Embeddings e Salvar
    print(f"🧠 Gerando Embeddings ({MODEL_NAME})... Isso pode demorar na 1ª vez.")
    device = get_device()
    encode_kwargs = {'normalize_embeddings': True}

    embeddings = HuggingFaceEmbeddings(model_name=MODEL_NAME, model_kwargs={"device": device}, encode_kwargs=encode_kwargs)
    
    vector_db = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=DB_PATH
    )
    print("✅ Banco de dados criado com sucesso em ./chroma_db")

if __name__ == "__main__":
    main()
