from langchain_huggingface import HuggingFaceEndpointEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv

load_dotenv()

embedding=HuggingFaceEndpointEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

documents = [
    "Python is a high-level, interpreted programming language known for its simplicity and readability. It is widely used in web development, data science, and machine learning.",

    "LangChain is a framework designed to build applications powered by large language models (LLMs). It helps developers integrate models with external data sources and APIs.",

    "Machine learning is a subset of artificial intelligence that focuses on building systems that can learn from data and improve performance over time without explicit programming.",

    "Groq provides fast inference for large language models and embeddings through their API. Developers use Groq for low-latency AI applications.",

    "Hugging Face offers pre-trained models for natural language processing tasks like embeddings, sentiment analysis, and text classification. It also provides an inference API for developers."
]

query = "Tell me about a framework"

query_embedding = embedding.embed_query(query)
documents_embeddings = embedding.embed_documents(documents)

scores=cosine_similarity([query_embedding], documents_embeddings)

index,score=sorted(list(enumerate(scores)), key=lambda x: x[1])[-1]

print(query)
print(documents[index])

print(f"Score is : {score}")