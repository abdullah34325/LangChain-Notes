from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document

embedder=HuggingFaceEmbeddings(model_name='./models/all-mpnet-base-v2')


documents = [
    Document(page_content="Soccer is one of the most popular sports worldwide,ball played by two teams of eleven players who try to score goals by getting the ball into the opposing team's net."),
    Document(page_content="Basketball is a fast-paced sport where two teams of five players each aim to score points by shooting the ball through a hoop."),
    Document(page_content="Tennis is a racket sport played individually or in doubles, where players hit a ball over a net, aiming to win points by making it difficult for the opponent to return."),
    Document(page_content="Cricket is a bat-and-ball game played between two teams of eleven players, focusing on scoring runs and taking wickets to win the match."),
    Document(page_content="Swimming is a competitive sport where athletes race in water using different strokes like freestyle, breaststroke, butterfly, and backstroke."),
    Document(page_content="Running or track and field events test speed and endurance, including sprints, middle-distance, long-distance races, hurdles, and relay events."),
    Document(page_content="Gymnastics is a sport requiring strength, flexibility, and balance, with athletes performing routines on apparatus such as the vault, bars, and floor."),
    Document(page_content="Rugby is a contact sport played with an oval ball, where teams score points by carrying, passing, or kicking the ball to the opponent's goal area."),
    Document(page_content="Cycling is both a competitive and recreational sport, including road racing, track cycling, mountain biking, and BMX events."),
    Document(page_content="Baseball is a bat-and-ball sport where two teams take turns batting and fielding, aiming to score runs by hitting the ball and running around bases.")
]

vector_store=Chroma(persist_directory='Sports_chroma_database', 
                    embedding_function=embedder,
                    collection_name='my_collection'
                    )

vector_store.add_documents(documents)

retriever=vector_store.as_retriever(search_type='mmr', search_kwargs={'k':3,'lambda_mult':0.9})

result=retriever.invoke("Which sports involve a ball?")

for i, doc in enumerate(result):

    print(f"-----Result Document{i+1}:")
    print(doc.page_content)
