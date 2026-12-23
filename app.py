import os
import glob
import numpy as np
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai

MODEL_NAME = "gemini-3.5-flash-lite"
THRESHOLD = 0.3
CHUNK_SIZE = 800
OVERLAP = 150

st.set_page_config(page_title="Ask India's Labour Data", page_icon="📊")
st.title("📊 Ask India's Labour Data")
st.caption("Answers come only from MoSPI PLFS PDFs, with file and page citations.")


def get_key():
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return None


@st.cache_resource
def load_index():
    chunks = []
    for path in sorted(glob.glob("docs/*.pdf")):
        name = os.path.basename(path)
        reader = PdfReader(path)
        for page_num, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or "").strip()
            start = 0
            while start < len(text):
                piece = text[start:start + CHUNK_SIZE].strip()
                if len(piece) > 50:
                    chunks.append((f"[{name}] {piece}", f"{name}, page {page_num}"))
                start += CHUNK_SIZE - OVERLAP
    if not chunks:
        return chunks, None, None
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    vectors = embedder.encode([c[0] for c in chunks], normalize_embeddings=True)
    return chunks, embedder, vectors


api_key = get_key()
if not api_key:
    st.error("GEMINI_API_KEY is not set.")
    st.stop()

chunks, embedder, chunk_vectors = load_index()
if not chunks:
    st.error("No text found. Put text-based PDFs in the docs folder.")
    st.stop()

client = genai.Client(api_key=api_key)
st.write(f"Loaded **{len(chunks)}** chunks from your documents.")

question = st.text_input("Ask a question about the documents:")

if question.strip():
    q_vector = embedder.encode([question], normalize_embeddings=True)[0]
    scores = chunk_vectors @ q_vector
    top = np.argsort(scores)[::-1][:4]
    top = [i for i in top if scores[i] >= THRESHOLD]

    if not top:
        st.warning("Not found in the documents.")
    else:
        context = "\n\n".join(chunks[i][0] for i in top)
        prompt = f"""Answer in one or two clear sentences using ONLY the context below.
If the answer is not in the context, reply exactly: Not found in the documents.

Context:
{context}

Question: {question}"""
        with st.spinner("Thinking..."):
            response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
        st.subheader("Answer")
        st.write(response.text)
        with st.expander("Sources used"):
            for i in top:
                st.write(f"- {chunks[i][1]} (score {scores[i]:.2f})")