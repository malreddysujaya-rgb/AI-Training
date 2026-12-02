# Model download behaviour

The project downloads these models automatically when `python app.py` is run for the first time:

1. `sentence-transformers/all-MiniLM-L6-v2` — FAQ/question embeddings.
2. `google/flan-t5-small` — local answer generation.

Python packages are installed with:

```bash
pip install -r requirements.txt
```

The model weights themselves are downloaded by the Hugging Face libraries at runtime and stored in the local Hugging Face cache. `requirements.txt` cannot itself contain or install model weights.
