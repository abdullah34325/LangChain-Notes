from langchain_groq import ChatGroq
from langchain_community.document_loaders import TextLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()



loader=TextLoader("chess_poem.txt",encoding="utf-8")




documents = loader.load()

prompt = PromptTemplate(
 template="Summarize the following text in 4 lines : {text}",
 input_variables=["text"]
 )

model=ChatGroq(model="llama-3.1-8b-instant")

parser=StrOutputParser()

chain=prompt | model | parser

response=chain.invoke({"text": documents[0].page_content})

print(response)