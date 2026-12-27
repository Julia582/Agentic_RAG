# Adaptive Cost-Aware Agentic RAG

A BTech project for searching enterprise documents across industries. The current Streamlit application connects to the existing local ChromaDB vector index and displays retrieved passages with document and page citations.

## Current implementation

- PDF extraction, text cleaning, page-aware JSON and semantic chunk generation scripts
- Embedding and Chroma indexing notebook using `BAAI/bge-small-en-v1.5`
- Streamlit Q&A, source viewer, filters and admin views
- Chroma vector retrieval through `ui/chroma_backend.py`
- BM25 retrieval notebook and evaluation artifacts under `data/processed/evaluation`

The blueprint targets five industries and 250 PDFs. These are targets. Check the actual corpus and index counts in the application. The Q&A uses LangGraph to retrieve passages, check for evidence and summarize with the selected provider. Hybrid fusion, adaptive model routing and iterative retrieval remain future work.

## Architecture

1. Extract PDF pages using the scripts in `scripts/`.
2. Clean and normalize page text into JSON.
3. Generate semantic chunks with source metadata.
4. Embed chunks and persist the collection in ChromaDB.
5. Encode each question with the same embedding model and query prefix used in the notebook.
6. Retrieve matching passages, apply UI filters and display citations.

## Project layout

```text
app.py                         Streamlit entry point
ui/
  agent.py                      LangGraph retrieval and summarization workflow
  chroma_backend.py             Chroma connection and query embeddings
  rag_adapter.py               Response formatting and lexical preview
  data_loader.py               Corpus metadata and file helpers
  views.py                     Streamlit screens
scripts/
  extract_pdfs.py               PDF extraction
  cleaned_json.py              Text cleaning and page conversion
  cleaned_txt_to_json.py       Page JSON conversion
  chunk_pages.py              Semantic chunk generation
  embedding.ipynb             Embedding and Chroma indexing
  BM25_Retrieval_Implementation.ipynb
  queries.py                  Evaluation query generation
data/processed/
  chroma_db/                  Persisted Chroma database
  chunk_clean_json/           Cleaned chunks
  cleaned_json/               Cleaned page records
  extracted_json/             Extracted page records
  evaluation/                 Evaluation queries and results
Adaptive_RAG_Data_Lifecycle_and_UI_Blueprint.docx
```

## Run locally

Use the project Python environment. From the project folder in PowerShell:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Select an industry and ask a question. Use View source to inspect the retrieved chunk and available original file. Keep the original PDFs in the project data folders for PDF viewing.

The default database is `data/processed/chroma_db` and the collection is `enterprise_rag_bge`. The first model load may download model weights if they are not cached. Retrieval does not require an LLM API key. Indexing and query embedding models must match.

Optional environment variables can be set before starting Streamlit.

```powershell
$env:CHROMA_PATH = "data/processed/chroma_db"
$env:CHROMA_COLLECTION = "enterprise_rag_bge"
$env:EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
```

Relative database paths are resolved from the project root. Chroma may write local database files when opening the persistent store. Back up the database before changing Chroma versions. Stop the app before rebuilding the index.

## Data preparation

The existing index can be queried immediately. For a new corpus, retain original PDFs and use the scripts and notebooks in order. Inspect their input and output paths before running. The semantic chunking script uses the OpenAI API and expects `OPENAI_API_KEY` in the environment or project `.env`. Evaluation query generation may require Google Gemini credentials. These operations can incur API charges. Keep credentials out of source control.

The embedding notebook contains collection deletion and recreation steps. Back up the existing database and review those cells before running them. Keep chunk IDs unique and preserve document ID, industry, filename, page range and section title.

## Retrieval and limitations

The query encoder uses normalized BGE embeddings and the prefix `Represent this sentence for searching relevant passages: `. Chroma returns cosine distances for the notebook's cosine collection. The displayed score is one minus distance and is not a calibrated probability.

The UI supports industry, document type and version filters. The existing notebook stores limited metadata, so absent document type and version fields use UI defaults. Verify source metadata before interpreting version or OCR status. Uploading files through Admin does not automatically extract, embed or index them.

## Evaluation

Use the queries and results in `data/processed/evaluation` to measure retrieval against expected chunk IDs. Compare vector retrieval with the BM25 notebook on the same questions and report Recall@k, MRR and latency. Include unanswerable questions and inspect source and page accuracy. Record the model, index version and test configuration with results.

## Next stages from the blueprint

1. Verify inventory coverage, extraction quality, duplicate documents and source traceability.
2. Combine BM25 and vector results using a tested fusion method.
3. Add grounded answer generation with citation validation and abstention.
4. Implement a testable controller for query complexity, retrieval depth and model budget.
5. Add bounded retrieval refinement and evaluate against the baseline.
6. Record latency, token use, cost and answer quality, then prepare deployment instructions.

## Data handling

Use documents approved for the project. Keep source files and backups separate from derived artifacts. Avoid committing API keys, private documents, virtual environments or large database files to a public repository.


## Agent settings

Open Settings in the Streamlit sidebar and select Offline or Online. The selection applies to new questions.

### Offline

Install Ollama, start it, and download the model once while connected.

```powershell
ollama pull qwen3:4b-instruct
ollama serve
```

If Ollama is already running, skip the serve command. The app calls the local Ollama endpoint at 127.0.0.1:11434. The BGE embedding model must also be cached locally. Offline mode requires both models to be present and makes no OpenAI request. Local inference speed depends on RAM and hardware. Set `OLLAMA_MODEL` before launch to choose another locally installed model.

### Online

Put a new OpenAI API key in the project `.env` file as `OPENAI_API_KEY`. Replace any key previously shared publicly or in chat. The default model is `gpt-4.1-mini`. Set `OPENAI_MODEL` to override it. Online requests send the question and retrieved passages to OpenAI and may incur charges.

### Workflow

LangGraph retrieves matching Chroma passages, branches to abstention when no passages are found, and otherwise summarizes with the selected provider. The app checks citation numbers and retains the source viewer. Citation number validation does not establish that every claim is supported. Review the source passages for important answers. Provider errors are shown in the UI and do not automatically switch providers.

## Request controls and answer checks

The workspace includes a live request status panel and a Stop request button. Stopping signals the worker and discards its result. Streaming model requests check for cancellation as response chunks arrive. A database operation or network wait may continue until it returns, and an online request may incur charges for work already performed.

Offline summaries are checked for valid citation numbers, citations in each nonempty paragraph, and numeric strings present in the supplied passages. These checks can reject otherwise valid formatting and do not verify every claim. Review the cited passages for important answers.

## Adaptive retrieval routing

LangGraph scores each question before retrieval. The current weights are provisional, explainable rules in `ui/retrieval_plan.py`.

- Easy questions use semantic search, except questions with quoted phrases or explicit alphanumeric identifiers, which use BM25 first. An empty BM25 result falls back to semantic search.
- Medium questions use hybrid search. Semantic and BM25 rankings are combined using reciprocal rank fusion.
- Hard questions use hybrid search and up to three queries when explicit separate tasks can be split safely. The original question is always included.

The score uses the highest matching task weight and a bonus for explicit multiple tasks. Lookup words, dates and ordinary conjunctions carry no weight. The thresholds are Easy below 1.5, Medium below 3.5 and Hard at 3.5 or above.

BM25 is built lazily from the same Chroma documents and chunk IDs, with an in-memory cache. Restart the app after changing the corpus, especially if records change without changing the count. All methods respect the existing filters. The answer details panel shows the selected route, score and reasons. Online and Offline modes remain independent of routing.

Evaluate each route against the same gold queries using Recall@5, MRR, answer quality and latency. Compare with fixed semantic, BM25 and hybrid baselines. The 35 existing evaluation questions are a small development set. Add independently labeled questions before drawing conclusions about routing accuracy.


## Current retrieval improvements

Settings now offers BM25 + rerank, BM25 (fast), and Evidence-aware (experimental). BM25 + rerank is the default based on the current development benchmark. The local MiniLM cross-encoder is stored under models/ms-marco-MiniLM-L-6-v2. It runs on CPU and requires no API key.

The Document selector limits retrieval to a chosen document. To add company names, edit data/processed/document_catalog.csv. Fill in company_name and optional aliases separated by |, then set reviewed to yes. Automatic filtering applies only when exactly one reviewed document matches. For comparisons or ambiguous names, choose documents carefully. The original evaluation labels remain unchanged.

The evidence-aware policy uses lexical coverage and question features to select BM25 or hybrid search before reranking. Its thresholds are provisional. Set RERANKER_PATH to override the local model directory. Select BM25 (fast) to avoid reranking.

## Evaluation results

See data/processed/evaluation/improvement_results for the audit and benchmark reports. Run scripts/evaluate_adaptive_rag.ipynb to compare retrieval policies. The notebook copies the Chroma directory before opening it. Stop Streamlit before copying the database.

The current evaluation contains 35 questions, 32 answerable. One gold chunk ID for Q007 is missing. Review evaluation_label_audit.csv against the original source before correcting labels. The answer benchmark used local Qwen3 4B with BM25 + rerank. Token F1 and abstention detection are rough automatic measures and require human review.
