from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document
from langchain.retrievers.multi_query import MultiQueryRetriever
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(model="llama-3.1-8b-instant")

embedder=HuggingFaceEmbeddings(model_name='./models/all-mpnet-base-v2')

vector_store=Chroma(persist_directory='Health_chroma_database', 
                    embedding_function=embedder,
                    collection_name='my_collection'
                    )

retriever=vector_store.as_retriever(search_type='similarity', search_kwargs={'k':5})


documents = [
    Document(page_content="Nutrition is essential for maintaining good health. A balanced diet includes fruits, vegetables, proteins, and whole grains."),
    Document(page_content="Exercise improves cardiovascular health, strengthens muscles, and boosts mental well-being."),
    Document(page_content="Mental health involves emotional, psychological, and social well-being, affecting how we think, feel, and behave."),
    Document(page_content="Sleep is crucial for physical recovery and cognitive function. Adults typically need 7-9 hours per night."),
    Document(page_content="Hydration is important for maintaining body functions, regulating temperature, and supporting digestion."),
    Document(page_content="Preventive healthcare includes vaccinations, regular check-ups, and screenings to detect potential health issues early."),
    Document(page_content="Chronic diseases like diabetes, heart disease, and hypertension require ongoing management and lifestyle changes."),
    Document(page_content="Stress management techniques such as meditation, yoga, and deep breathing exercises can improve overall health."),
    Document(page_content="Public health focuses on protecting communities through disease prevention, health education, and policy initiatives."),
    Document(page_content="Healthy habits like avoiding smoking, limiting alcohol, and maintaining a healthy weight contribute to long-term wellness.")
]

vector_store.add_documents(documents)

query="What are the key components of a healthy lifestyle?"

similarity_retrieved=retriever.invoke(query)

mqr=MultiQueryRetriever.from_llm(retriever=vector_store.as_retriever(search_type='similarity', search_kwargs={'k':5}),
                        llm=model)

multiquery_retrieved=mqr.invoke(query)

print("-----Similarity Retrieved Documents:")
for i, doc in enumerate(similarity_retrieved):
    print(f"Document {i+1}: {doc.page_content}")
print("\n-----Multi-Query Retrieved Documents:")
for i, doc in enumerate(multiquery_retrieved):
    print(f"Document {i+1}: {doc.page_content}")