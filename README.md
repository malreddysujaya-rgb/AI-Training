# Online Shopping FAQ Assistant using Local RAG

A beginner-friendly Retrieval-Augmented Generation (RAG) project. It retrieves FAQ information from ChromaDB and generates a response using a locally downloaded language model.

## No API key required

This project does **not** use OpenAI API or any paid API. It uses:

- ChromaDB: local vector database
- `sentence-transformers/all-MiniLM-L6-v2`: local embedding model
- `google/flan-t5-small`: local text-generation model
- Transformers and PyTorch: run the language model locally

## Important note about model downloads

`requirements.txt` installs Python libraries, not model weights. The model weights are downloaded automatically from Hugging Face the first time `app.py` runs, then cached on your computer. An internet connection is required for that first download. Subsequent runs can use the cached models offline.

## Project structure

```text
day-01-rag-faq-assistant/
├── app.py
├── data/
│   └── faqs.json
├── requirements.txt
├── .gitignore
└── README.md
```

The `chroma_db/` folder is generated automatically when the app runs. It is excluded from GitHub because it can be rebuilt from `faqs.json`.

## Requirements

- Python 3.10 or 3.11 recommended
- VS Code
- Internet connection for installing packages and downloading models on first run
- Several GB of free disk space recommended for Python packages and model cache

## Setup and run in VS Code (Ubuntu/Linux)

Open a terminal in VS Code and run:

```bash
cd path/to/day-01-rag-faq-assistant
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

On first run, the embedding model and language model will download automatically. This may take several minutes. Keep the terminal open until the app says it is ready.

Ask questions such as:

- How long does delivery take?
- Can I cancel my order?
- What payment methods are accepted?
- How long do refunds take?
- Do you provide international shipping?

Type `exit` to stop.

## Windows setup

```powershell
py -3.11 -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

## GitHub submission

Create a GitHub repository named `ai-training`. From the parent folder containing this project:

```bash
git init
git add .
git commit -m "Add local RAG FAQ assistant"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/ai-training.git
git push -u origin main
```

If the repository should match the training structure `ai-training/day-01/`, place this project folder's contents inside the `day-01` directory before committing.

Never commit virtual environments, downloaded model caches, API keys, or the generated ChromaDB folder.

## How the RAG workflow works

1. Load the FAQ dataset from `data/faqs.json`.
2. Convert FAQ documents into embeddings using Sentence Transformers.
3. Store and search embeddings in ChromaDB.
4. Retrieve the closest FAQ documents for a customer question.
5. Pass retrieved context and the question to the local FLAN-T5 model.
6. Return a grounded answer or a fallback when the retrieved result is too distant.

## Notes and limitations

- This is a learning/demo application, not a production customer-support system.
- The retrieval distance threshold is a starting point and should be evaluated with test questions.
- A small local model may occasionally produce imperfect wording. Always verify its answers against the FAQ context.
- If the machine has limited RAM, the first model load may be slow.
