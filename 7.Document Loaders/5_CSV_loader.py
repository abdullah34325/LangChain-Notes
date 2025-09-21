from langchain_community.document_loaders import CSVLoader
from dotenv import load_dotenv

load_dotenv()

loader = CSVLoader(file_path="wine.csv", encoding="utf-8")
data = loader.load()


print(data[3].page_content)
print(f"Total Pages: {len(data)}")