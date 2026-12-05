import streamlit as st
import PyPDF2 
from sentence_transformers import SentenceTransformer 
import faiss
import numpy as np
import textwrap
import time
import traceback
from gtts import gTTS
import io
import os
from dotenv import load_dotenv
load_dotenv()

from test_inference import chatbot 
with st.sidebar:
    st.header("Configuration")
    uploaded_file = st.file_uploader("Upload a file", type=["pdf", "txt"])

# Use a Groq API key from the environment or Streamlit secrets (no UI prompt).
groq_api_key = os.getenv("GROQ_API_KEY") or os.getenv("groq_api_key")
if not groq_api_key:
    try:
        groq_api_key = st.secrets.get("GROQ_API_KEY") or st.secrets.get("groq_api_key")
    except Exception:
        groq_api_key = None



@st.cache_resource(show_spinner=False)
def load_embed_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


if "history" not in st.session_state:
    st.session_state.history = [] 

for role, message in st.session_state.history:
    st.chat_message(role).write(message) 

if "text_chunks" not in st.session_state:
    st.session_state.text_chunks = None
if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None
if "uploaded_filename" not in st.session_state:
    st.session_state.uploaded_filename = None

if uploaded_file is not None:
    if st.session_state.text_chunks is None or st.session_state.faiss_index is None or st.session_state.uploaded_filename != uploaded_file.name:
        if uploaded_file.type == "text/plain":
            text = uploaded_file.read().decode("utf-8")
        else:
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() or ""

        chunks = textwrap.wrap(text, width=1000, break_long_words=False)
        st.session_state.text_chunks = chunks
        st.session_state.uploaded_filename = uploaded_file.name

        embed_model = load_embed_model()
        chunk_embeddings = embed_model.encode(chunks, convert_to_tensor=False)
        embedding_dim = chunk_embeddings.shape[1]
        index = faiss.IndexFlatL2(embedding_dim)
        index.add(np.array(chunk_embeddings).astype("float32"))
        st.session_state.faiss_index = index
else:
    st.warning("Please upload a file to start chatting.")


query = st.chat_input("Ask a question about the document")

if query:
    if st.session_state.text_chunks is None:
        st.error("Please upload and process a file first.")
    else:
        st.chat_message("user").write(query)
        st.session_state.history.append(("user", query))

        
        embed_model = load_embed_model()
        query_embedding = embed_model.encode([query])

        distances, indices = st.session_state.faiss_index.search(np.array(query_embedding).astype("float32"), k=4)       
        retrieved_texts = [st.session_state.text_chunks[i] for i in indices[0]]
        context = " ".join(retrieved_texts)
        prompt = f"""
        You are a helpful assistant. Use ONLY the context provided below to answer the question. 
        If the answer is not in the context, respond with: 'I could not find an answer in the provided document.' 
        
        Context: {context}
        
        Question: {query}
        """
        
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""

            if not groq_api_key:
                assistant_response = "Set GROQ_API_KEY in .env, then restart the app."
            else:
                try:
                    assistant_response = chatbot(prompt, groq_api_key)
                except Exception as e:
                    tb = traceback.format_exc()
                    print(tb)
                    assistant_response = f"An error occurred: {e}\n\nTraceback:\n{tb}"
            
            full_response = assistant_response
            message_placeholder.markdown(full_response)
           
            st.divider()
            try:
                tts = gTTS(full_response, lang='en', slow=False)
                audio_buffer = io.BytesIO()
                tts.write_to_fp(audio_buffer)
                audio_buffer.seek(0)
                st.audio(audio_buffer, format='audio/mp3')
            except Exception as e:
                st.error(f"Failed to generate audio: {e}")           
            st.session_state.history.append(("assistant", full_response))
