from langchain.text_splitter import RecursiveCharacterTextSplitter

from dotenv import load_dotenv

load_dotenv()  # take environment variables from .env.


splitter=RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=0,
)

text = "This is a sample text that will be split into smaller chunks based on the specified chunk size and overlap.\n" \
"This is a sample text that will be split into smaller chunks based on the specified chunk size and overlap.\n" \
"This is a sample text that will be split into smaller chunks based on the specified chunk size and overlap.\n" \
"This is a sample text that will be split into smaller chunks based on the specified chunk size and overlap.\n" \
"This is a sample text that will be split into smaller chunks based on the specified chunk size and overlap.\n" \
"This is a sample text that will be split into smaller chunks based on the specified chunk size and overlap.\n"

chunks = splitter.split_text(text)
print(chunks)