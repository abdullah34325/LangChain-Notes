from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint

from dotenv import load_dotenv
load_dotenv()

llm = HuggingFaceEndpoint(
repo_id="mistralai/Mistral-7B-Instruct-v0.2",
task="text-generation"

)

model=ChatHuggingFace(
    llm=llm
)


result=(model.invoke("write me a short and funny story of 20 words on any topic"))

print(result.content)