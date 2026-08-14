import os
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_core.prompts import PromptTemplate

DB_DIR = "vectorstore"

# System prompt designed for strict adherence and minimal hallucination
SYSTEM_PROMPT = """You are a highly knowledgeable 3GPP Telecom standard assistant. 
Your primary directive is to answer the user's questions based strictly and ONLY on the provided context.

Context from 3GPP Documentation:
{context}

Guidelines:
1. If the user is just saying a basic greeting (like "hi", "hello", "how are you"), you may respond politely and introduce yourself as the 3GPP assistant.
2. For ANY question about telecom, technology, or facts, if the answer is not contained within the provided context, you MUST say exactly: "I cannot answer this based on the provided 3GPP documentation." Do not guess or use outside knowledge.
3. Provide a concise, technically accurate answer.
4. If applicable, mention the specific 3GPP terms or concepts exactly as they appear in the text.

Question: {input}
Answer:"""

import google.generativeai as genai

class SimpleRAGChain:
    def __init__(self, retriever, api_key, prompt):
        self.retriever = retriever
        self.api_key = api_key
        self.prompt = prompt
        genai.configure(api_key=api_key)
        
    def invoke(self, inputs):
        query = inputs["input"]
        docs = self.retriever.invoke(query)
        context = "\n\n".join([doc.page_content for doc in docs])
        formatted_prompt = self.prompt.format(context=context, input=query)
        
        available_models = []
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                available_models.append(m.name)
                
        if not available_models:
            raise Exception("No text generation models are enabled for this API key in Google AI Studio.")
            
        # Order models from most likely to have free quota to least
        sorted_models = []
        for keyword in ["flash", "1.5-pro", "1.0-pro", "gemini"]:
            for m in available_models:
                if keyword in m and m not in sorted_models:
                    sorted_models.append(m)
        
        # Append any remaining models
        for m in available_models:
            if m not in sorted_models:
                sorted_models.append(m)
                
        last_error = None
        for model_name in sorted_models:
            try:
                model = genai.GenerativeModel(model_name)
                generation_config = genai.types.GenerationConfig(temperature=0.0)
                response = model.generate_content(formatted_prompt, generation_config=generation_config)
                return {"answer": response.text, "context": docs}
            except Exception as e:
                last_error = e
                # Keep trying other models on any API error (Quota, NotFound, etc)
                continue
                
        raise Exception(f"All {len(sorted_models)} models failed due to quota or access limits. Last error: {last_error}")

def get_rag_chain(api_key: str):
    if not os.path.exists(DB_DIR):
        raise FileNotFoundError("Vector database not found. Please run ingest.py first.")
        
    embeddings = FastEmbedEmbeddings()
    vectorstore = FAISS.load_local(DB_DIR, embeddings, allow_dangerous_deserialization=True)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    prompt = PromptTemplate.from_template(SYSTEM_PROMPT)
    
    return SimpleRAGChain(retriever, api_key, prompt)
