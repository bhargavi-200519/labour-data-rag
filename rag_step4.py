import os
import glob
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL_NAME = "gemini-3.5-flash-lite"
THRESHOLD = 0.3
CHUNK_SIZE = 800    # characters per chunk
OVERLAP = 150       # characters shared between neighbouring chunks

# 1. Read every PDF in the docs folder and cut it into chunks
chunks = []   # each item: (text, "file.pdf, page N")
for path in glob.glob("docs/*.pdf"):
    reader = PdfReader(path)
    for page_num, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        start = 0
        while start < len(text):
            piece = text[start:start + CHUNK_SIZE].strip()
            if len(piece) > 50:
                chunks.append((piece, f"{os.path.basename(path)}, page {page_num}"))
            start += CHUNK_SIZE - OVERLAP

if not chunks:
    print("No text found. Put text-based PDFs in the docs folder.")
    raise SystemExit

# 2. Embed all chunks
embedder = SentenceTransformer("all-MiniLM-L6-v2")
chunk_vectors = embedder.encode([c[0] for c in chunks], normalize_embeddings=True)
print(f"Loaded {len(chunks)} chunks. Type 'quit' to exit.")

# 3. Ask questions
while True:
    question = input("\nAsk a question: ")
    if question.lower() == "quit":
        break
    if not question.strip():
        continue

    q_vector = embedder.encode([question], normalize_embeddings=True)[0]
    scores = chunk_vectors @ q_vector
    top = np.argsort(scores)[::-1][:4]
    top = [i for i in top if scores[i] >= THRESHOLD]

    if not top:
        print("Not found in the documents.")
        continue

    context = "\n\n".join(chunks[i][0] for i in top)
    prompt = f"""Answer in one or two clear sentences using ONLY the context below.
If the answer is not in the context, reply exactly: Not found in the documents.

Context:
{context}

Question: {question}"""

    response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    print("\nAnswer:", response.text)
    print("\nSources used:")
    for i in top:
        print(f"- {chunks[i][1]} (score {scores[i]:.2f})")