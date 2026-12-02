"""
Online Shopping FAQ Assistant - Local RAG
All models run locally after their first download from Hugging Face.
No OpenAI API key or paid API is required.
"""
import json
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from transformers import pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "faqs.json"
DB_DIR = BASE_DIR / "chroma_db"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "google/flan-t5-small"
MAX_COSINE_DISTANCE = 0.65


def load_faqs():
    with DATA_FILE.open("r", encoding="utf-8") as file:
        return json.load(file)


def initialize_vector_database(faqs):
    print("\n[1/3] Loading local embedding model...")
    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )

    print("[2/3] Initializing ChromaDB...")
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_or_create_collection(
        name="shopping_faqs",
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"},
    )

    documents = [
        f"Question: {faq['question']}\nAnswer: {faq['answer']}"
        for faq in faqs
    ]
    ids = [f"faq_{i}" for i in range(len(faqs))]

    collection.upsert(documents=documents, ids=ids)
    print(f"Stored {collection.count()} FAQs in ChromaDB.")
    return collection


def load_local_llm():
    print("\n[3/3] Loading local language model...")
    print("The first run downloads the model. Later runs use the cached copy.")
    generator = pipeline(
        task="text2text-generation",
        model=LLM_MODEL,
        device=-1,  # CPU; no GPU is required
    )
    print("Local language model is ready.")
    return generator


def generate_answer(question, collection, generator):
    results = collection.query(
        query_texts=[question],
        n_results=3,
        include=["documents", "distances"],
    )

    documents = results["documents"][0]
    distances = results["distances"][0]

    if not documents or not distances or distances[0] > MAX_COSINE_DISTANCE:
        return (
            "Sorry, I couldn't find this information in the available FAQs. "
            "Please contact customer support."
        )

    # Give the local model the closest retrieved FAQ context.
    context = "\n".join(documents[:2])
    prompt = (
        "Answer the customer question using only the FAQ context below. "
        "Do not add facts that are not in the context. "
        "If the context does not answer the question, say the information "
        "is not available in the FAQs.\n\n"
        f"FAQ context:\n{context}\n\n"
        f"Customer question: {question}\n"
        "Helpful answer:"
    )

    output = generator(
        prompt,
        max_new_tokens=100,
        do_sample=False,
        truncation=True,
    )
    answer = output[0]["generated_text"].strip()
    return answer or "Sorry, I couldn't generate an answer from the available FAQs."


def main():
    print("=" * 62)
    print("       ONLINE SHOPPING FAQ ASSISTANT - LOCAL RAG")
    print("=" * 62)
    print("No API key required. Models run locally on your computer.")

    faqs = load_faqs()
    collection = initialize_vector_database(faqs)
    generator = load_local_llm()

    print("\nAssistant is ready!")
    print("Ask a question, or type 'exit' to stop.")
    print("-" * 62)

    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Assistant: Thank you for using the FAQ assistant!")
            break
        if not question:
            print("Please enter a question.")
            continue

        answer = generate_answer(question, collection, generator)
        print(f"\nAssistant: {answer}")


if __name__ == "__main__":
    main()
