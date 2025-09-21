from langchain_community.document_loaders import WebBaseLoader
from dotenv import load_dotenv

load_dotenv()

url = "https://jamesclear.com/articles"

loader = WebBaseLoader(url)
data = loader.load()


print(data[0].page_content[:500])
print(f"Total Pages: {len(data)}")