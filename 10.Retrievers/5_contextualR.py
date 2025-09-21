from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from dotenv import load_dotenv  

load_dotenv()

model=ChatGroq(model_name='llama-3.1-8b-instant', temperature=0)
compresser=LLMChainExtractor.from_llm(model)

embedder=HuggingFaceEmbeddings(model_name='./models/all-mpnet-base-v2')

vector_store=Chroma(persist_directory='chroma_database', 
                    embedding_function=embedder,
                    collection_name='my_collection'
                    )

retriever=vector_store.as_retriever(search_type='similarity', search_kwargs={'k':2})


compression_retriever=ContextualCompressionRetriever(
    base_retriever=retriever,
    base_compressor=compresser
)

query="Who is the captain of Lahore Qalandars?"
result=compression_retriever.invoke(query)

print(result[0].page_content)
print("----------------------------------------")
print(result[1].page_content)