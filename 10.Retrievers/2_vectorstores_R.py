from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document

embedder=HuggingFaceEmbeddings(model_name='./models/all-mpnet-base-v2')

vector_store=Chroma(persist_directory='chroma_database', 
                    embedding_function=embedder,
                    collection_name='my_collection'
                    )

retriever=vector_store.as_retriever(search_type='similarity', search_kwargs={'k':2})

result=retriever.invoke("Who is the captain of Lahore Qalandars?")


print(result[0].page_content) 