from langchain_core.tools import tool,InjectedToolArg
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from typing import Annotated
import requests
import streamlit as st


st.title("Specialized for Currency converting")
st.write("An AI assistant Specially convert currencies at real time")



load_dotenv()
@tool
def get_conversion_rate(base_currency:str,target_currency:str) :

    """Fetches the conversion rate from the exchange api """
    url=f"https://v6.exchangerate-api.com/v6/3e2cc21dc7fe28722ffb7941/pair/{base_currency}/{target_currency}"
    response=requests.get(url)
    return response.json()

@tool 
def convert(base_currency_value:float , conversion_rate:Annotated[float,InjectedToolArg]) -> float:
    """Convert base currency to target currency by multiplying conversion rate with base conversion value!  conversion rate will be injected later"""
    return base_currency_value*conversion_rate

model = ChatGroq(model="llama-3.1-8b-instant")

model_with_tool=model.bind_tools([convert,get_conversion_rate])

query=st.text_input("Enter which currency to convert")
if st.button('Excecute'):

    tools=model_with_tool.invoke(query).tool_calls
    for t in tools:
        if t["name"] == "get_conversion_rate":
            rate=get_conversion_rate.invoke(tools[0]['args'])['conversion_rate']
            tools[1]['args']['conversion_rate']=rate
        elif t["name"]=="convert":
            result=convert.invoke(tools[1]['args'])
        else :
            print("Function Execution completed!!!")
    st.write(result)
