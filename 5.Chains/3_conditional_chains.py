from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableBranch,RunnableLambda
from pydantic import BaseModel, Field
from typing import Literal
from langchain_core.output_parsers import PydanticOutputParser  
from dotenv import load_dotenv
load_dotenv()

model = ChatGroq(model="llama-3.1-8b-instant")


class Review(BaseModel):
    sentiment: Literal["positive", "negative"]=Field( description="The sentiment of the review either 'positive' or 'negative'")

parser1 = PydanticOutputParser(pydantic_object=Review)
template1=PromptTemplate(
    input_variables=["review"],
    template="Classify the sentiment from the review {review} \n{format_instructions}",
    partial_variables={"format_instructions": parser1.get_format_instructions()}
)

classifier_chain = template1 | model | parser1


template2=PromptTemplate(
    input_variables=["review"],
    template="Generate an appropriate response for this positive review : {review}. do not use commas and any other details just write response without company name either"
)

template3=PromptTemplate(
    input_variables=["review"],
    template="Generate an appropriate response for this negative review : {review}. Do not use commas and any other details just write response witout company name either"
)


parser2 = StrOutputParser()

branch_chain = RunnableBranch(  
  (lambda x: x.sentiment == "positive",  template2 | model |parser2),
  (lambda x: x.sentiment == "negative",  template3 | model |parser2),
  RunnableLambda(lambda x: "Could not find sentiment")
)

chain=classifier_chain | branch_chain

result=chain.invoke({"review": "I hated this product!"})

print(result)

chain.get_graph().print_ascii()