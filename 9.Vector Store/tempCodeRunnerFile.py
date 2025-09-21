from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document
from dotenv import load_dotenv

embedder=HuggingFaceEmbeddings(model_name='./models/all-mpnet-base-v2')