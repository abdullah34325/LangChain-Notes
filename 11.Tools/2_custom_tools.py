#simple custom tool
# from langchain_core.tools import tool
# @tool
# def add(a:int,b:int) -> int :
#     """Adding two numbers"""
#     return a+b

# print(add.invoke({'a':3,'b':4}))


# using pydantic 

# from langchain.tools import StructuredTool
# from pydantic import BaseModel,Field

# class Multiply_Schema(BaseModel):
#     a:int =Field(required=True,description="First number to multipy")
#     b:int =Field(required=True,description="Second number to multipy")

# def multiply_function(a,b):
#     return a*b

# multiply_tool=StructuredTool.from_function(
#     func=multiply_function,
#     name="multiply",
#     description="Multiply two numbers",
#     args_schema=Multiply_Schema
# )

# print(multiply_tool.invoke({'a':3,'b':4}))


# Using BaseTool 

from langchain.tools import BaseTool
from typing import Type
from pydantic import BaseModel,Field

class Multiply_Schema(BaseModel):
    a:int =Field(required=True,description="First number to multipy")
    b:int =Field(required=True,description="Second number to multipy")

class Multiply_Tool(BaseTool):
    name : str= "multiply"
    description : str="Multiply two numbers"

    args_schema : Type[BaseModel]=Multiply_Schema

    def _run(self, a:int,b:int) ->int:
        return a*b

multiply_tool=Multiply_Tool()

print(multiply_tool.invoke({'a':3,'b':4}))


