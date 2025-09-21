from langchain_groq import ChatGroq
import streamlit as st
from dotenv import load_dotenv
load_dotenv()

model = ChatGroq(model="llama-3.1-8b-instant")


st.title("Chat with Groq")

st.header("Ask a question:")

user_input = st.text_input("Your question:")

if st.button("Submit"):
    response = model.invoke(user_input)
    st.write("Response:")
    st.write(response.content)