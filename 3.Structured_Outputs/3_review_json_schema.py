from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()


model = ChatGroq(model="llama-3.1-8b-instant")

json_schema={
  "title": "Review",
  "type": "object",
  "properties": {
    "summary": {
      "type": "string",
      "description": "Write down the summary of the review"
    },
    "sentiment": {
      "type": "string",
      "enum": ["positive", "neutral", "negative"],
      "description": "Write down the sentiment of the review"
    },
    "pros": {
      "type": "array",
      "items": {
        "type": "string"
      },
      "description": "Write down all the pros of the product"
    },
    "cons": {
      "type": "array",
      "items": {
        "type": "string"
      },
      "description": "Write down all the cons of the product"
    },
    "name": {
      "type": "string",
      "description": "Write down the name of the person who reviewed the product"
    }
  },
  "required": ["summary", "sentiment"]
}


structured_model=model.with_structured_output(json_schema)

result = structured_model.invoke("""I recently purchased the new wireless noise-canceling headphones from
SonicBeat, and overall, I’m impressed but not completely satisfied. 
 The sound quality is excellent, especially the deep bass and clear vocals.
  Battery life is also strong, lasting me almost three full days of regular use.
 The noise cancellation feature works well in most situations,
 though I noticed it struggles a bit in very loud environments like airplanes.
 On the downside, the headphones feel a little heavy after wearing them for
  more than an hour, which makes them uncomfortable for long listening sessions
 . The touch controls on the ear cups are also a bit too sensitive, and I often
  pause or skip tracks by accident. The price is on the higher side
  compared to similar models,
  but I guess you’re paying for the brand and build quality.
 In short, these headphones are a great choice 
 for music lovers who want premium sound and
  reliable noise cancellation, but if comfort is your top priority,
  you might want to explore lighter options.
    Reviewed by Ahsan Mehmood
                                 """)

print(result)