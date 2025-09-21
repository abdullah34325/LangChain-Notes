from langchain.text_splitter import RecursiveCharacterTextSplitter,Language

from dotenv import load_dotenv

load_dotenv()  # take environment variables from .env.


splitter=RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=400,
    chunk_overlap=0,
)

text = """class Car:
    # Constructor (called when we create an object)
    def __init__(self, brand, model, year):
        self.brand = brand
        self.model = model
        self.year = year

    # Method (function inside a class)
    def start(self):
        print(f"{self.brand} {self.model} is starting...")

    def stop(self):
        print(f"{self.brand} {self.model} is stopping...")

# Create objects from the class
car1 = Car("Toyota", "Corolla", 2020)
car2 = Car("Honda", "Civic", 2022)

# Use object methods
car1.start()
car1.stop()

car2.start()
car2.stop()
"""

chunks = splitter.split_text(text)
print(chunks[1]) 