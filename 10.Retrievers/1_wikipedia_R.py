from langchain_community.retrievers import WikipediaRetriever
from dotenv import load_dotenv

query = "What is LangChain?"


load_dotenv()

retriever=WikipediaRetriever(
    top_k=2,
    language="en")

docs = retriever.invoke(query)
for doc in docs:
    print("-----")
    print("Title:", doc.metadata['title'])
    print(doc.page_content)
    print("Source:", doc.metadata['source'])

print(f"\n\nTotal Results: {len(docs)}")