from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document
from dotenv import load_dotenv

embedder=HuggingFaceEmbeddings(model_name='./models/all-mpnet-base-v2')


doc1 = Document(
    page_content="Babar Azam is the captain of Pakistan's national team. He plays as a top-order batsman and is one of the most consistent performers in world cricket.",
    metadata={"name": "Babar Azam", "role": "Batsman", "psl_team": "Peshawar Zalmi", "captain": True}
)

doc2 = Document(
    page_content="Shaheen Shah Afridi is Pakistan's leading fast bowler. Known for his deadly new-ball swing, he captains Lahore Qalandars in the PSL.",
    metadata={"name": "Shaheen Afridi", "role": "Bowler", "psl_team": "Lahore Qalandars", "captain": True}
)

doc3 = Document(
    page_content="Sarfaraz Ahmed is a former Pakistan captain and a wicketkeeper-batsman. He has been a long-time captain of Quetta Gladiators in the PSL.",
    metadata={"name": "Sarfaraz Ahmed", "role": "Wicketkeeper-Batsman", "psl_team": "Quetta Gladiators", "captain": True}
)

doc4 = Document(
    page_content="Shadab Khan is a Pakistani all-rounder and vice-captain in white-ball formats. He leads Islamabad United in the PSL.",
    metadata={"name": "Shadab Khan", "role": "All-rounder", "psl_team": "Islamabad United", "captain": True}
)

doc5 = Document(
    page_content="Mohammad Rizwan is a wicketkeeper-batsman known for his consistent T20 performances. He captains Multan Sultans in the PSL.",
    metadata={"name": "Mohammad Rizwan", "role": "Wicketkeeper-Batsman", "psl_team": "Multan Sultans", "captain": True}
)

docs=[doc1, doc2, doc3, doc4, doc5]

load_dotenv()

vector_store=Chroma(persist_directory='chroma_database', 
                    embedding_function=embedder,
                    collection_name='my_collection'
                    )

vector_store.add_documents(docs)
print(vector_store._collection.get(include=["embeddings","documents","metadatas"]))
