from langchain.schema.runnable import RunnableSequence, RunnableParallel
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model=ChatGroq(model="llama-3.1-8b-instant", temperature=0)

template1=PromptTemplate(
    input_variables=["topic"],
    template="Write 1 advantage of the following topic: {topic}",
)

template2=PromptTemplate(
    input_variables=["topic"],
    template="Write 1 disadvantage of the following topic: {topic}",
)

parser = StrOutputParser()

runnable = RunnableParallel({
   'advantages': RunnableSequence(template1, model, parser),
   'disadvantages': RunnableSequence(template2, model, parser)
})

result = runnable.invoke({"topic":"Disposable batteries"})

print("advantage:", result['advantages'])
print("disadvantage:", result['disadvantages'])