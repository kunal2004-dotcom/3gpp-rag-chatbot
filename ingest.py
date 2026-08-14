import os
import glob
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = "data"
DB_DIR = "vectorstore"

def ingest_documents():
    print("Starting document ingestion...")
    
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("ERROR: GOOGLE_API_KEY environment variable not found.")
        print("Please set it or create a .env file containing GOOGLE_API_KEY=your_key")
        return
        
    pdf_files = glob.glob(os.path.join(DATA_DIR, "*.pdf"))
    
    if not pdf_files:
        print(f"No PDF files found in {DATA_DIR}/ directory. Please add 3GPP PDFs.")
        return
    
    documents = []
    for pdf_file in pdf_files:
        print(f"Loading {pdf_file}...")
        loader = PyPDFLoader(pdf_file)
        docs = loader.load()
        documents.extend(docs)
        
    print(f"Loaded {len(documents)} pages in total.")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"Split documents into {len(chunks)} chunks.")
    
    print("Initializing FastEmbed model...")
    embeddings = FastEmbedEmbeddings()
    
    print("Creating FAISS vector store...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    
    os.makedirs(DB_DIR, exist_ok=True)
    vectorstore.save_local(DB_DIR)
    print(f"Vector store saved to {DB_DIR}/ successfully!")

if __name__ == "__main__":
    ingest_documents()
