from langchain_groq import ChatGroq
from typing import TypedDict,Annotated,Literal,Optional
from dotenv import load_dotenv
from pydantic import BaseModel,Field
load_dotenv()


model = ChatGroq(model="llama-3.1-8b-instant")

class Review(BaseModel):
    summary: str= Field(description="Write down the summary of the review")
    sentiment: Literal["positive", "neutral", "negative"] = Field(description="Write down the sentiment of the review")
    pros: Optional[list[str]] = Field(default=None, description="Write down all the pros of the product")
    cons: Optional[list[str]] = Field(default=None, description="Write down all the cons of the product")
    name : Optional[str] = Field(default=None, description="Write down the name of the person who reviewed the product")

structured_model=model.with_structured_output(Review)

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

result_dict = result.model_dump()
print(result_dict)