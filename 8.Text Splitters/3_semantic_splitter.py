from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from dotenv import load_dotenv

load_dotenv()

splitter = SemanticChunker(
    HuggingFaceEndpointEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2"),breakpoint_threshold_type='standard_deviation',
    breakpoint_threshold_amount=1
)

text="""
Football is one of the most popular sports in the world, enjoyed by millions of fans across different countries. It is a team game played between two sides, where each team tries to score goals by kicking the ball into the opponent’s net. Football is known for its fast pace, teamwork, and thrilling moments that bring excitement to both players and spectators.
Pakistan is a country in South Asia, located at the crossroads of Central and Western Asia. It is known for its rich history, cultural diversity, and breathtaking landscapes, including mountains, deserts, and fertile plains. Pakistan has four provinces: Punjab, Sindh, Khyber Pakhtunkhwa, and Balochistan, each with its unique traditions and heritage.
"""

chunks = splitter.create_documents([text])

print(f"Number of chunks: {len(chunks)}"
      )
print("Chunks:" , chunks)