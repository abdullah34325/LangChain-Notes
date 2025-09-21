from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()

model=ChatGroq(temperature=2,model="llama-3.1-8b-instant")


print((model.invoke("write me a short and funny story of 20 words on any topic")).content)