from langchain.schema.runnable import RunnableSequence
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model=ChatGroq(model="llama-3.1-8b-instant", temperature=0)

template=PromptTemplate(
    input_variables=["topic"],
    template="Write 3 to 4 lines about the following topic: {topic}",
)

parser = StrOutputParser()

runnable = RunnableSequence(template, model, parser)

result = runnable.invoke({"topic":"RunnableSequence"})

print(result)