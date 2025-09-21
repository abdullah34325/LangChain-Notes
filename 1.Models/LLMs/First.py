from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()

llm=ChatGroq(temperature=0,model="llama-3.1-8b-instant")

response=llm.invoke("What is the capital of india")


print(response.content)