# app.py

import streamlit as st
import os
import nest_asyncio
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Apply the nest_asyncio patch
nest_asyncio.apply()

# --- Secure API Key Configuration for Streamlit Cloud ---
# The API key is fetched from Streamlit's secrets management.
# You need to set this in your Streamlit Cloud app settings.
try:
    GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
except KeyError:
    st.error("GOOGLE_API_KEY not found in Streamlit secrets. Please add it to your app's secrets.")
    st.stop()


# --- Function Definitions ---

def get_pdf_text(pdf_docs):
    """
    Extracts text from a list of uploaded PDF files.
    """
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def get_text_chunks(text):
    """
    Splits a long text into smaller, manageable chunks.
    """
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    chunks = text_splitter.split_text(text)
    return chunks

def get_vector_store(text_chunks):
    """
    Creates and saves a FAISS vector store from text chunks.
    This function will create embeddings for each chunk and store them.
    """
    if not text_chunks:
        st.error("No text chunks to process. Please check the PDF content.")
        return
    
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=GOOGLE_API_KEY)
    
    # Create the vector store and save it locally in a 'faiss_index' folder
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    # The 'faiss_index' folder will be created in the Streamlit Cloud container
    vector_store.save_local("faiss_index")
    st.success("Vector store created and saved successfully!")

def get_conversational_chain():
    """
    Creates the question-answering chain with a custom prompt.
    """
    prompt_template = """
    You are an expert assistant. Answer the question as detailed as possible from the provided context. 
    If the answer is not in the provided context, just say, "The answer is not available in the context".
    Don't provide a wrong answer.\n\n
    Context:\n {context}?\n
    Question: \n{question}\n

    Answer:
    """
    model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.3, google_api_key=GOOGLE_API_KEY)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)
    return chain

def user_input(user_question):
    """
    Handles the user's question, retrieves relevant documents, and gets the answer.
    """
    # Initialize embeddings to load the local vector store
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=GOOGLE_API_KEY)
    
    # Check if the vector store exists before trying to load it
    if not os.path.exists("faiss_index"):
        st.error("Vector store not found. Please upload and process a PDF first.")
        return "Please process a PDF first."

    # Load the saved vector store
    # allow_dangerous_deserialization is needed for FAISS with LangChain
    try:
        new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    except Exception as e:
        st.error(f"Failed to load the vector store. Please process a PDF first. Error: {e}")
        return "An error occurred while loading the document index."

    # Find the top 3 most similar documents (chunks) for the user's question
    docs = new_db.similarity_search(user_question, k=3)
    
    # Get the conversational chain
    chain = get_conversational_chain()
    
    # Get the response from the LLM
    response = chain({"input_documents": docs, "question": user_question}, return_only_outputs=True)
    
    return response["output_text"]


# --- Streamlit App UI ---

def main():
    # Set the title and a simple header for the app
    st.set_page_config(page_title="Chat with PDF using Gemini", layout="wide")
    st.header("Chat with your PDF using Gemini Pro 💬")

    # --- Sidebar for File Upload ---
    with st.sidebar:
        st.title("Menu")
        # The file uploader widget
        pdf_docs = st.file_uploader("Upload your PDF Files", accept_multiple_files=True)
        
        # A button to trigger the processing
        if st.button("Process PDF"):
            if pdf_docs:
                with st.spinner("Processing your PDFs..."):
                    # 1. Extract text
                    raw_text = get_pdf_text(pdf_docs)
                    
                    # 2. Split into chunks
                    text_chunks = get_text_chunks(raw_text)
                    
                    # 3. Create and save vector store
                    get_vector_store(text_chunks)
            else:
                st.error("Please upload at least one PDF file.")

    # --- Main Chat Interface ---
    
    # Initialize chat history in session state if it doesn't exist
    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "assistant", "content": "Hello! Upload a PDF and ask me anything about it."}]

    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Accept user input using the chat input widget
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        # Display user message in chat message container
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get the assistant's response
        with st.spinner("Thinking..."):
            response = user_input(prompt)
            # Add assistant response to chat history
            st.session_state.messages.append({"role": "assistant", "content": response})
            # Display assistant response in chat message container
            with st.chat_message("assistant"):
                st.markdown(response)

# Entry point for the script
if __name__ == "__main__":
    main()
