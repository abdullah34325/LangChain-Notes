from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv


load_dotenv()

@tool
def add(a:int,b:int) -> int :
    """Adding two numbers"""
    return a+b

tools={
     'add':add
}

model = ChatGroq(model="llama-3.1-8b-instant")

model_with_tool=model.bind_tools([add])


messages=[HumanMessage("what is 10 + 55. answer in simple english ")]

result=model_with_tool.invoke(messages)

messages.append(result)

add_result=tools[result.tool_calls[0]['name']].invoke(result.tool_calls[0])
messages.append(add_result)

print(model_with_tool.invoke(messages).content)
