from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate , MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
import os
from dotenv import load_dotenv

load_dotenv()


model = ChatGroq(model="llama-3.1-8b-instant")

template=ChatPromptTemplate.from_messages([
    ('system','{system_input}'),
    MessagesPlaceholder(variable_name="chat_history"),
    ('human','{human_input}')
])
new_session = []  
chat_history = []
folder = "ChatHistory"

if os.path.isdir(folder):
    n = len(os.listdir(folder))   # count all files

    for i in range(1, n+1):   # loop through files in order
        with open(f"{folder}/chat_history{i}.txt", "r", encoding="utf-8") as f:
            chat_history.extend(f.readlines())

system_input=input("Describe the system : ")



while True:
    human_input = input("You: ")

    if human_input.lower() in ["exit", "quit"]:
        # Save only this session's new chat
        os.makedirs(folder, exist_ok=True)
        file_count = len(os.listdir(folder)) + 1
        filename = os.path.join(folder, f"chat_history{file_count}.txt")

        with open(filename, "w", encoding="utf-8") as f:
            for msg in new_session:
                f.write(repr(msg) + "\n")

        print(f"New conversation saved to {filename}")
        break

    # Build prompt
    prompt = template.invoke(
        {
            "system_input": system_input,
            "human_input": human_input,
            "chat_history": chat_history
        }
    )

    # Get response
    response = model.invoke(prompt)

    # Print response
    print("AI:", response.content)

    # Update both histories
    human_msg = HumanMessage(content=human_input)
    ai_msg = AIMessage(content=response.content)
    chat_history.extend([human_msg, ai_msg])
    new_session.extend([human_msg, ai_msg])  

# print(chat_history)
