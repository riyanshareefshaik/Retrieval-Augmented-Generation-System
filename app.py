import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

st.set_page_config(page_title="RAG System", page_icon="🤖", layout="wide")

st.title("🤖 RAG Question Answering System")

# Sidebar for configuration
st.sidebar.header("Configuration")

# Document upload section
st.sidebar.subheader("Document Processing")
uploaded_file = st.sidebar.file_uploader(
    "Upload a document (PDF or DOCX)", 
    type=['pdf', 'docx']
)

if uploaded_file is not None:
    # Save uploaded file
    docs_dir = "docs"
    if not os.path.exists(docs_dir):
        os.makedirs(docs_dir)
    
    file_path = os.path.join(docs_dir, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    st.sidebar.success(f"File uploaded: {uploaded_file.name}")
    
    # Process document button
    if st.sidebar.button("Process Document"):
        with st.spinner("Processing document..."):
            try:
                # Load document based on file type
                if file_path.endswith('.pdf'):
                    loader = PyPDFLoader(file_path)
                elif file_path.endswith('.docx'):
                    loader = Docx2txtLoader(file_path)
                else:
                    st.error("Unsupported file type")
                    st.stop()
                
                documents = loader.load()
                
                # Split text
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=500,
                    chunk_overlap=50
                )
                chunks = splitter.split_documents(documents)
                
                # Create embeddings
                embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
                
                # Create vector store
                db = FAISS.from_documents(chunks, embeddings)
                db.save_local("rag_db")
                
                st.session_state.db = db
                st.success(f"✅ Successfully processed {len(chunks)} chunks from {uploaded_file.name}")
                
            except Exception as e:
                st.error(f"Error processing document: {str(e)}")

# Load existing vector store if available
if "db" not in st.session_state and os.path.exists("rag_db"):
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        db = FAISS.load_local("rag_db", embeddings, allow_dangerous_deserialization=True)
        st.session_state.db = db
        st.sidebar.success("✅ Loaded existing vector database")
    except Exception as e:
        st.sidebar.error(f"Error loading vector database: {str(e)}")

# Question answering section
st.header("Ask Questions")

if "db" in st.session_state:
    # Model selection
    model_name = st.selectbox(
        "Select LLM Model",
        ["llama2", "mistral", "codellama"],
        index=0
    )
    
    # Question input
    question = st.text_input("Enter your question:", placeholder="What would you like to know about the document?")
    
    if question:
        with st.spinner("Generating answer..."):
            try:
                # Initialize LLM
                llm = Ollama(model=model_name)
                
                # Create retriever
                retriever = st.session_state.db.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": 3}
                )
                
                # Create prompt template
                template = """
                Use the following context to answer the question. 
                If you don't know the answer, just say that you don't know.
                Keep the answer concise and relevant to the question.
                
                Context: {context}
                
                Question: {question}
                
                Answer:
                """
                
                from langchain_core.prompts import PromptTemplate
                prompt = PromptTemplate(
                    template=template,
                    input_variables=["context", "question"]
                )
                
                # Create RAG chain using LCEL
                rag_chain = (
                    {"context": retriever, "question": RunnablePassthrough()}
                    | prompt
                    | llm
                    | StrOutputParser()
                )
                
                # Get answer
                answer = rag_chain.invoke(question)
                
                # Get source documents
                docs = retriever.invoke(question)
                
                # Display answer
                st.subheader("Answer:")
                st.write(answer)
                
                # Display source documents
                with st.expander("Source Documents"):
                    for i, doc in enumerate(docs):
                        st.write(f"**Document {i+1}:**")
                        st.write(doc.page_content)
                        st.write("---")
                        
            except Exception as e:
                st.error(f"Error generating answer: {str(e)}")
                st.info("Make sure Ollama is running and the selected model is downloaded")
else:
    st.info("Please upload and process a document first, or ensure an existing vector database is available.")

# Instructions
st.sidebar.markdown("---")
st.sidebar.subheader("Instructions:")
st.sidebar.markdown("""
1. Upload a PDF or DOCX file
2. Click "Process Document" 
3. Select an LLM model
4. Ask questions about your document

**Note:** Make sure Ollama is running on your system:
```bash
ollama serve
```

Download models with:
```bash
ollama pull llama2
ollama pull mistral
```
""")