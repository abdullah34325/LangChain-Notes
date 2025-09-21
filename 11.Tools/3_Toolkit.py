from langchain_core.tools import tool
@tool
def add(a:int,b:int) -> int :
    """Adding two numbers"""
    return a+b

@tool
def multiply(a:int,b:int) -> int :
    """Multiplying two numbers"""
    return a*b


class MathToolkit:
    def get_tools(self):
        return [add,multiply]

math_tool_kit=MathToolkit()
math_tools=math_tool_kit.get_tools()

print(f"Addition : {math_tools[0].invoke({'a':4,'b':3})} ")


print(f"Multiplication  {math_tools[1].invoke({'a':4,'b':3})}")