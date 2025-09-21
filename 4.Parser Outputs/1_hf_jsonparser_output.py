from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser  
from dotenv import load_dotenv
load_dotenv()

parser=JsonOutputParser()

template=PromptTemplate(

    template="write me a short and funny story of 20 words on cat.\n {format_instruction}",
    partial_variables={"format_instruction": parser.get_format_instructions()},
    input_variables=[]
) 

 

llm = HuggingFaceEndpoint(
repo_id="mistralai/Mistral-7B-Instruct-v0.2",
task="text-generation"

)

model=ChatHuggingFace(
    llm=llm
)

chain=template | model | parser
result= chain.invoke({})

print(result)