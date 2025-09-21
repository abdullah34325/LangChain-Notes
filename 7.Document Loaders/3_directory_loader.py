from langchain_community.document_loaders import DirectoryLoader, TextLoader
from dotenv import load_dotenv

load_dotenv()

loader=DirectoryLoader(
    path='txt_files',
    glob='*.txt',
    loader_cls=TextLoader
)

documents = loader.load()


#instead of load() you can also use lazy_load() to load documents as needed
#documents = loader.lazy_load()  this is usefull for large directories and saves memory
 
print(f'First document content: {documents[0].page_content}')
