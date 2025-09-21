from langchain.schema.runnable import RunnableSequence, RunnableParallel,RunnablePassthrough,RunnableLambda
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

def counter(text):
    return len(text.split())

model=ChatGroq(model="llama-3.1-8b-instant", temperature=0.8)

template=PromptTemplate(
    input_variables=["topic"],
    template="Write one funny and short joke on this {topic}",
)



parser = StrOutputParser()

joke_generator = RunnableSequence(template, model, parser)

words_counter = RunnableParallel({
   'joke': RunnablePassthrough(),
   'counts': RunnableLambda(counter)
})

runnable=RunnableSequence(
    joke_generator,
    words_counter
)

result = runnable.invoke({"topic":"AI"})

print("Joke:", result['joke'])
print("Word Count:", result['counts'])