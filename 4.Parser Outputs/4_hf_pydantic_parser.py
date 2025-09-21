from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser  
from pydantic import BaseModel, Field
from dotenv import load_dotenv
load_dotenv()

class Person(BaseModel):
    name: str = Field(description="Name of the person.")
    age: int = Field(description="Age of the person.")
    location: str = Field(description="Location of the person.")

parser=PydanticOutputParser(pydantic_object=Person  )

template=PromptTemplate(

    template="write me name age and location for a fictional character with profession {profession}\n {format_instruction}",
    partial_variables={"format_instruction": parser.get_format_instructions()},
    input_variables=["profession"]
) 

 

llm = HuggingFaceEndpoint(
repo_id="mistralai/Mistral-7B-Instruct-v0.2",
task="text-generation"

)

model=ChatHuggingFace(
    llm=llm
)

chain=template | model | parser
result= chain.invoke({'profession':'doctor'})

print(result)