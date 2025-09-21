from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage , HumanMessage , AIMessage

from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(model="llama-3.1-8b-instant")

messages = [  
]
system_message=input("Describe the system : ")
messages.append(SystemMessage(content=system_message))
n=0
while True : 

    human_message=input("You: ")
    if human_message.lower() in ["exit","quit","stop"]:
        break
    messages.append(HumanMessage(content=human_message))
    response = model.invoke(messages)
    messages.append(AIMessage(content=response.content))
    n+=2
    print("AI:", messages[n].content)


print(messages)