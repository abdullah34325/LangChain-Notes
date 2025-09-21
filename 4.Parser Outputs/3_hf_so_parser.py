from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser  
from langchain.output_parsers import StructuredOutputParser,ResponseSchema
from dotenv import load_dotenv
load_dotenv()


schema=[
    ResponseSchema(name='fact_1', description='Fact 1 about topic'),
    ResponseSchema(name='fact_2', description='Fact 2 about topic'),
    ResponseSchema(name='fact_3', description='Fact 3 about topic')
]
parser=StructuredOutputParser.from_response_schemas(schema)

template=PromptTemplate(

    template="write me 3 facts on {topic}\n {format_instruction}",
    partial_variables={"format_instruction": parser.get_format_instructions()},
    input_variables=["topic"]
) 

 

llm = HuggingFaceEndpoint(
repo_id="mistralai/Mistral-7B-Instruct-v0.2",
task="text-generation"

)

model=ChatHuggingFace(
    llm=llm
)

chain=template | model | parser
result= chain.invoke({'topic':'black hole'})

print(result)