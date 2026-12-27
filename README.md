# Goa Government Scheme Assistant

An AI-powered Retrieval-Augmented Generation (RAG) application that answers questions using information retrieved from a government scheme PDF.

## Tech stack

- Streamlit
- LangChain
- PyMuPDF
- Hugging Face `sentence-transformers/all-MiniLM-L6-v2`
- FAISS vector database
- Groq LLM (`openai/gpt-oss-20b`)

## Project structure

```text
Goa-Government-Scheme-Assistant/
├── app.py
├── build_index.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── Scheme Detail.pdf
└── vectorstore/
    ├── index.faiss
    └── index.pkl
```

## Run locally

1. Install Python.
2. Open Command Prompt in this project folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Put your source PDF at `data/Scheme Detail.pdf`.
6. Build the FAISS index:

   ```bash
   python build_index.py
   ```

   This creates `vectorstore/index.faiss` and `vectorstore/index.pkl`.

7. Set your Groq API key.

   **Windows Command Prompt (temporary for this terminal):**
   ```cmd
   set GROQ_API_KEY=your_groq_api_key
   ```

   Or create `.streamlit/secrets.toml`:
   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   ```

   Never commit your API key to GitHub.

8. Start the website:

   ```bash
   streamlit run app.py
   ```

If the FAISS index is not present, the app can create it from the PDF on its first run. The PDF must be included in the deployed repository for that first build.

## Deploy publicly with Streamlit Community Cloud

1. Create a GitHub repository and upload this project.
2. Make sure `app.py`, `requirements.txt`, and `data/Scheme Detail.pdf` are included.
3. Do not upload your API key or `.streamlit/secrets.toml`.
4. Open https://share.streamlit.io/ and sign in with GitHub.
5. Choose **Create app**, select your repository, branch, and `app.py`.
6. In the app's **Advanced settings / Secrets**, add:

   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   ```

7. Deploy. Streamlit will install the packages and launch the app.
8. Share the public app URL with friends. They can open it in their browsers; they do not need your Python installation.

## Important notes

- The source scheme PDF is not included in this starter project. Add your own PDF to `data/Scheme Detail.pdf`.
- The app creates and caches the FAISS index on first launch if it does not already exist. This may take a few minutes because the embedding model must be downloaded and the PDF indexed.
- If you have already generated `vectorstore/index.faiss` and `vectorstore/index.pkl`, you can include those files in GitHub to avoid rebuilding on the first launch. Only use pickle files you generated and trust.
- Check that the selected Groq model is available to your Groq API account. If it is unavailable, update `LLM_MODEL` in `app.py` to a currently supported model.
- The app is an independent information tool, not an official government portal. Users should verify important information with the relevant department.
