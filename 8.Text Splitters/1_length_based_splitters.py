from langchain.text_splitter import CharacterTextSplitter

from dotenv import load_dotenv

load_dotenv()  # take environment variables from .env.


splitter=CharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=0,
    separator=''
)

text = "This is a sample text that will be split into smaller chunks based on the specified chunk size and overlap." \
"This is a sample text that will be split into smaller chunks based on the specified chunk size and overlap." \
"This is a sample text that will be split into smaller chunks based on the specified chunk size and overlap." \
"This is a sample text that will be split into smaller chunks based on the specified chunk size and overlap." \
"This is a sample text that will be split into smaller chunks based on the specified chunk size and overlap." \
"This is a sample text that will be split into smaller chunks based on the specified chunk size and overlap."

chunks = splitter.split_text(text)
print(chunks)