from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()

model=ChatGoogleGenerativeAI(temperature=0,model="gemini-2.5-pro")


print((model.invoke("write me a short and funny story of 20 words on any topic")).content)