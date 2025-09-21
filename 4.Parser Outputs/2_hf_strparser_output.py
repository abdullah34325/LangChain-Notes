from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

template1=PromptTemplate(
    input_variables=["topic"],
    template="write me a short and funny story of 20 words on {topic}"
) 

template2=PromptTemplate(
    input_variables=["text"],
    template="Summarize the following text: {text}"
) 

llm = HuggingFaceEndpoint(
repo_id="mistralai/Mistral-7B-Instruct-v0.2",
task="text-generation"

)

model=ChatHuggingFace(
    llm=llm
)
parser=StrOutputParser()

chain= template1 | model | parser | template2 | model | parser

result=(chain.invoke("a cat"))

print(result)