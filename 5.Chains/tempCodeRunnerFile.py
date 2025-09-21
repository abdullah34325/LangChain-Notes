template2=PromptTemplate(
    input_variables=["review"],
    template="Generate an appropriate response for this positive review : {review}"
) 

template3=PromptTemplate(
    input_variables=["review"],
    template="Generate an appropriate response for this negative review : {review}"
)


parser2 = StrOutputParser()

branch_chain = RunnableBranch(  
  (lambda x: x.sentiment == "positive",  template2 | model |parser2),
  (lambda x: x.sentiment == "negative",  template3 | model |parser2),
  RunnableLambda(lambda x: "Could not find sentiment")
)

chain=classifier_chain | branch_chain