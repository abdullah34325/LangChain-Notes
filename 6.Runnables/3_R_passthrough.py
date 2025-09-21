from langchain.schema.runnable import RunnableSequence, RunnableParallel,RunnablePassthrough
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model=ChatGroq(model="llama-3.1-8b-instant", temperature=0.8)

template1=PromptTemplate(
    input_variables=["topic"],
    template="Write one funny and short question on this {topic}",
)

template2=PromptTemplate(
    input_variables=["question"],
    template="Write a funny and short answer to this question : {question}",
)

parser = StrOutputParser()

question_generator = RunnableSequence(template1, model, parser)

answer_generator = RunnableParallel({
   'question': RunnablePassthrough(),
   'answer': RunnableSequence(template2, model, parser)
})

runnable=RunnableSequence(
    question_generator,
    answer_generator
)

result = runnable.invoke({"topic":"AI"})

print("Question:", result['question'])
print("Answer:", result['answer'])