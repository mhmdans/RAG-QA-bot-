import os
import re
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware 
from pydantic import BaseModel

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.schema import Document

load_dotenv()

DATA_PATH = r"users data source path"

class RAGQuery(BaseModel):
    query: str
    
class RAGResponse(BaseModel):
    query: str
    answer: str
    source_documents: list[dict] | None = None

qa_chain = None
llm = None 

def normalize_markdown_for_rag(markdown_text):
    markdown_text = re.sub(r'(\d+)\s*\n\s*(Workers)', r'\2: \1', markdown_text, flags=re.IGNORECASE)
    markdown_text = re.sub(r'- 2 Offices\s*\n\s*', r'Offices: 2\n\n', markdown_text)
    markdown_text = markdown_text.replace(r'\|', ' | ')
    markdown_text = re.sub(r'\n{3,}', '\n\n', markdown_text)
    cleaned_lines = [line.strip() for line in markdown_text.splitlines()]
    normalized_text = '\n'.join(cleaned_lines)
    normalized_text = re.sub(r'\n{3,}', '\n\n', normalized_text)
    return normalized_text

def initialize_rag_components():
    global qa_chain, llm 
    
    if not os.environ.get("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY environment variable is not set. Check your .env file path.")

    print("--- Starting RAG component initialization ---")
    
    llm = ChatGoogleGenerativeAI(model='gemini-2.5-pro', temperature=0)

    loader = DirectoryLoader(
        path=DATA_PATH,
        glob="*.md",
        loader_cls=TextLoader,
        recursive=True,
        show_progress=True,
        loader_kwargs={'autodetect_encoding': True}
    )
    documents = loader.load()
    
    for doc in documents:
        doc.page_content = normalize_markdown_for_rag(doc.page_content)

    text_splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.MARKDOWN,
        chunk_size=600, 
        chunk_overlap=70 
    )
    all_chunks = text_splitter.split_documents(documents)
    print(f"Total chunks created: {len(all_chunks)}")

    try:
        embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
        vectorstore = Chroma.from_documents(
            documents=all_chunks,
            embedding=embeddings,
        )
    except Exception as e:
        print(f"Error during embedding/vectorstore creation: {e}")
        raise RuntimeError("Failed to initialize RAG components.")
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    CUSTOM_PROMPT_TEMPLATE = """
You are an expert Q&A Assistant for Quantum Bases. Use the following retrieved context to answer the user's question.
IMPORTANT INSTRUCTION: Format your final answer as **raw, plain text**. Do not use Markdown characters like asterisks (*), hashes (#), or numbered lists. Use standard hyphenation (-) for bullet points.
Context:
{context}
Question:
{question}
Clean Answer:"""
    custom_prompt = PromptTemplate(
        template=CUSTOM_PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": custom_prompt}, 
        return_source_documents=True
    )
    print("--- RAG components initialized successfully ---")

app = FastAPI(
    title="LangChain RAG Service",
    description="A service for Q&A over Quantum Bases documents.",
    version="1.0.0"
)

origins = ["*"] 

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"], 
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    try:
        initialize_rag_components()
    except RuntimeError as e:
        print(f"Startup failed: {e}")


@app.get("/")
def read_root():
    return {"status": "ok", "service": "RAG API ready"}

@app.post("/generate", response_model=RAGResponse)
async def generate_answer_endpoint(request: RAGQuery):
    if qa_chain is None:
        raise HTTPException(status_code=503, detail="RAG service is not yet initialized or failed to start.")
        
    user_query = request.query

    try:
        result = qa_chain.invoke({"query": user_query})
        
        sources = [
            {"content": doc.page_content[:150] + "...", 
             "metadata": doc.metadata}
            for doc in result.get('source_documents', [])
        ]
        
        return RAGResponse(
            query=user_query,
            answer=result['result'],
            source_documents=sources
        )
        
    except Exception as e:
        print(f"RAG Chain execution error for query '{user_query}': {e}")
        raise HTTPException(status_code=500, detail="Internal RAG generation error.")
