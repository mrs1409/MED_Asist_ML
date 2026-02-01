# 🚀 MedQuest Quick Start Guide

Get MedQuest up and running in 5 minutes!

## Prerequisites

- ✅ Python 3.9 or higher installed
- ✅ OpenAI API key (or Ollama for local LLM)
- ✅ 4GB+ RAM
- ✅ Internet connection (for initial setup)

## Step-by-Step Setup

### 1. Install Dependencies (2 minutes)

```bash
pip install -r requirements.txt
```

This installs:
- LangChain for RAG
- ChromaDB for vector storage
- Sentence Transformers for embeddings
- Streamlit for UI
- Document parsers (PyPDF, python-docx, pandas)

### 2. Configure Environment (30 seconds)

Create `.env` file:

```bash
# Copy the example
cp .env.example .env

# Edit .env and add your OpenAI API key
# OPENAI_API_KEY=sk-your-key-here
```

**Alternative:** Use local Ollama (free, no API key needed)
```bash
# In .env, comment out OpenAI and uncomment:
# OLLAMA_MODEL=llama2
# OLLAMA_BASE_URL=http://localhost:11434
```

### 3. Initialize Vector Database (5-10 minutes, one-time)

```bash
python setup.py
```

This will:
- Load all documents from `Data/` folder
- Preprocess and chunk them
- Generate embeddings
- Create and persist vector database
- Run a test query

**Expected output:**
```
[1/5] Loading documents from Data directory...
   ✓ Loaded 1,234 documents
[2/5] Preprocessing documents...
   ✓ Preprocessed 1,234 documents
[3/5] Chunking documents...
   ✓ Created 2,456 chunks
[4/5] Creating vector database...
   ✓ Vector database created and saved to ./chroma_db
[5/5] Verifying setup...
   ✓ Vector store contains 2,456 chunks
✓ Setup Complete!
```

### 4. Launch Application (10 seconds)

```bash
streamlit run app.py
```

Browser will open automatically at `http://localhost:8501`

### 5. Use MedQuest

1. **Click "Initialize System"** in sidebar (loads vector store - instant)
2. **Enter a question** like "What are the symptoms of diabetes?"
3. **Click "Search"**
4. **View results** with source citations and confidence scores!

## Sample Queries to Try

```
1. What are the symptoms and treatment for diabetes?
2. What clinical trials are documented?
3. What equipment is available in the Hematology lab?
4. Summarize patient P10321's clinical observations
5. What are the WHO guidelines for gestational diabetes?
6. What medications are prescribed for hypertension?
```

## Query Modes

- **Standard Query**: Direct Q&A for specific questions
- **Multi-Document Synthesis**: Combines information from many sources
- **Conversational**: Remembers chat history for follow-up questions

## Quick Demo

Want to see sample queries with results?

```bash
python demo.py
```

This runs 6 demo queries and saves results to `demo_results/`

## Troubleshooting

### "Vector store not found"
→ Run `python setup.py` first

### "OpenAI API key not found"
→ Add `OPENAI_API_KEY` to `.env` file

### "Module not found"
→ Run `pip install -r requirements.txt`

### Slow responses
→ Reduce `TOP_K_RESULTS` in `.env` (try 3 instead of 5)

## File Structure

```
MedQuest/
├── app.py              # Streamlit web app (run this)
├── setup.py            # One-time initialization
├── demo.py             # Sample queries demo
├── requirements.txt    # Dependencies
├── .env                # Your config (create this)
│
├── src/                # Core code
│   ├── document_loaders.py
│   ├── chunking.py
│   ├── vector_store.py
│   └── rag_pipeline.py
│
├── Data/               # Your medical data
└── chroma_db/          # Vector database (created by setup)
```

## Next Steps

1. ✅ Explore the UI features
2. ✅ Try different query modes
3. ✅ Test with your own questions
4. ✅ Export results as JSON
5. ✅ Read PRESENTATION.md for technical details

## Support

- 📖 Full documentation: `README.md`
- 🎯 Technical details: `PRESENTATION.md`
- 💻 Code: Check `src/` folder
- 🐛 Issues: Check error messages and troubleshooting section

---

**That's it! You're ready to win the hackathon!** 🏆

**JAI SHREE RAM** 🙏
