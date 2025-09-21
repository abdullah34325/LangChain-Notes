from langchain_community.document_loaders import PyPDFLoader
from dotenv import load_dotenv

load_dotenv()



loader=PyPDFLoader("CEH_HOF_Report_2023.pdf")

documents = loader.load() 

print(f"First Page: {documents[0].page_content}")


# Some most common PDF Loaders:

# PyPDFLoader          → basic PDF text/page loader (uses PyPDF2)  
# PDFMinerLoader       → better text layout extraction  
# PyMuPDFLoader        → fast, supports images & metadata  
# UnstructuredPDFLoader→ handles messy PDFs with layout info  
# OnlinePDFLoader      → load PDFs directly from URL  
# PDFPlumberLoader     → good for extracting tables/structured text  
