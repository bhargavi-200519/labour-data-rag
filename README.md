# 📊 Ask India's Labour Data

A question-answering app built with **Retrieval-Augmented Generation (RAG)**. It answers questions about India's labour market using only official MoSPI PLFS (Periodic Labour Force Survey) press notes, and shows the **file name and page number** behind every answer. If the documents do not contain the answer, it says so instead of guessing.

**Live demo:** https://labour-data-rag.streamlit.app/

![App screenshot](screenshot.png)

## Why I built this

Official labour reports are long and full of tables. Finding one number, such as the October 2026 unemployment rate, means reading many pages. This app returns the figure in seconds with a page reference, so anyone can verify it.

## How it works

1. **Load:** `pypdf` reads every PDF in the `docs/` folder, page by page.
2. **Chunk:** each page is cut into 800-character pieces with 150 characters of overlap. Every chunk keeps its file name and page number.
3. **Embed:** `sentence-transformers` (`all-MiniLM-L6-v2`) turns each chunk into a vector.
4. **Retrieve:** the question is embedded the same way, and NumPy finds the top 4 chunks by cosine similarity (minimum score 0.3).
5. **Refuse:** if no chunk reaches the threshold, the app says "Not found in the documents."
6. **Generate:** the best chunks and the question go to the Gemini API, which is told to answer using only that text.
7. **Cite:** the app lists the file, page and score of every chunk used.

## Tech stack

| Part | Tool |
| --- | --- |
| Language | Python |
| PDF reading | pypdf |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Similarity search | NumPy |
| Answer generation | Google Gemini API (google-genai) |
| Web app | Streamlit |
| Evaluation | Excel (`RAG_evaluation.xlsx`) |

## Data

MoSPI monthly PLFS press notes for **August, September and October 2026**, downloaded from [mospi.gov.in](https://www.mospi.gov.in). The PDFs are in the `docs/` folder. All data belongs to the Ministry of Statistics and Programme Implementation, Government of India.

## Evaluation

I tested the app with 10 questions and checked each answer against the PDF page it cited. The full table is in `RAG_evaluation.xlsx`.

| Result | Count |
| --- | --- |
| Correct | _fill in_ |
| Partly correct | _fill in_ |
| Wrong | _fill in_ |

**Accuracy:** _fill in_ out of 10 questions.

Questions about things not in the documents (a future year, an unrelated topic, a month that is not loaded) should return "Not found in the documents." The sheet records whether they did.

## Limitations

- Only the text of each PDF is read. Tables and charts are not interpreted.
- The three press notes use near-identical wording, so chunks from different months can outrank each other. For example, a September page can rank above the October page for an October question.
- Embedding search is weak at arithmetic and comparisons across months.
- Only three documents are loaded, so the evaluation is small.

## Run it locally

1. Install Python and clone this repository.
2. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Get a free API key from [Google AI Studio](https://aistudio.google.com/api-keys) and set it in your terminal. Never put the key in the code or commit it.
   ```
   # Windows PowerShell
   $env:GEMINI_API_KEY="your-key-here"
   ```
4. Start the app:
   ```
   streamlit run app.py
   ```

`rag_step4.py` is the same pipeline as a terminal program (`python rag_step4.py`).

## Deploy on Streamlit Community Cloud

Push the repo to GitHub, create a new app on [share.streamlit.io](https://share.streamlit.io) with `app.py` as the main file, and add `GEMINI_API_KEY = "your-key"` under **Advanced settings → Secrets**.

## Next steps

- Month/file filter to fix the month mix-up, then re-run the evaluation to measure the improvement
- Feedback buttons and a usage log
- Trend chart of the monthly unemployment rate
- Support for uploading your own PDF

## Author

Sai Bhargavi · CSE student · [LinkedIn link](https://www.linkedin.com/in/sai-bhargavi-07500a395/)