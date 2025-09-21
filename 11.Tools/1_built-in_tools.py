from langchain_community.tools import DuckDuckGoSearchRun,ShellTool



# search_tool=DuckDuckGoSearchRun()
# print(search_tool.invoke("where is pakistan located"))

shell_tool=ShellTool(
    allowed_commands=['ls','pwd','echo']
)
print(shell_tool.invoke('whoami'))
