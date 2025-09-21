from langchain.schema.runnable import RunnableSequence, RunnableParallel,RunnablePassthrough,RunnableLambda,RunnableBranch
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

def counter(text):
    return len(text.split())

model=ChatGroq(model="llama-3.1-8b-instant", temperature=0.8)

template1=PromptTemplate(
    input_variables=["topic"],
    template="Write a detailed notes on {topic}",
)

template2=PromptTemplate(
    input_variables=["text"],
    template="Summarize this text in few 5 lines : {text} \nDont write that 'here is summary' or some thing, just give the summary.",
)

parser = StrOutputParser()

notes_generator = RunnableSequence(template1, model, parser)

notes_summarizer = RunnableBranch(
   (lambda x: len(x.split()) > 500, RunnableSequence(template2, model, parser)),
   RunnablePassthrough()
)

runnable=RunnableSequence(
    notes_generator,
    notes_summarizer
)

result = runnable.invoke({"topic":"AI"})

print("Notes:", result)
