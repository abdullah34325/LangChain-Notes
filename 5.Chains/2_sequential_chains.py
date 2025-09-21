from langchain_groq import ChatGroq
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableParallel
from dotenv import load_dotenv
load_dotenv()

template1=PromptTemplate(
    input_variables=["text"],
    template="write me an important notes of {text}"
) 

template2=PromptTemplate(
    input_variables=["text"],
    template="Generate me a 5 short question answers from the following text: {text}"
) 

template3=PromptTemplate(
    input_variables=["notes", "questions"],
    template="Merge me these two texts: {notes} and {questions}"
)

llm = HuggingFaceEndpoint(
repo_id="mistralai/Mistral-7B-Instruct-v0.2",
task="text-generation"

)

model1=ChatHuggingFace(
    llm=llm
)
model2 = ChatGroq(model="llama-3.1-8b-instant")

parser=StrOutputParser()

parallel_chain = RunnableParallel(
    {
        "notes": template1 | model1 | parser,
        "questions": template2 | model2 | parser
    }
)
merge_chain = template3 | model1 | parser
chain = parallel_chain | merge_chain

text="""Chains in LangChain: An In-Depth Guide

Chains are one of the core abstractions in LangChain. They allow you to combine multiple components into a single workflow. The simplest chain is a sequential chain. In a sequential chain, the output of one component becomes the input of the next. For example, you can have a prompt template → LLM → output parser chain. The chain ensures that each step executes in order. Chains can help you encapsulate logic for tasks like summarization or question-answering.

There are also parallel chains, which run multiple components at the same time. Parallel chains are useful when you need to process the same input in multiple ways. For instance, generating summary and questions from a single text. Parallel chains return a dictionary with outputs from each branch. LangChain supports RunnableParallel, which manages parallel execution. RunnableParallel takes a mapping of branch names to runnables. Each branch can be its own mini-chain. Outputs are automatically combined into a single dict.

To connect sequential and parallel chains, you need to handle input/output mapping carefully. This is because the output of a sequential chain may not match the input format of a parallel chain. LangChain provides RunnableMap to map variables between steps. RunnableMap can transform a single value into a dict with multiple keys. This is essential when feeding the same input to multiple parallel branches.

Chains can include LLMs, prompt templates, output parsers, or even other chains. This makes them highly flexible. Output parsers are used to structure and validate LLM output. Without parsers, raw LLM output can be inconsistent. For example, you might want a string, JSON, or a Pydantic model. StrOutputParser is the simplest parser; it just ensures output is a string. JSONOutputParser ensures output is valid JSON. PydanticOutputParser parses output into a typed Python object. Using parsers helps prevent runtime errors in downstream tasks.

Chains can also use conditionals to decide the next step. For example, if an LLM response contains a keyword, choose one chain; otherwise, choose another. LangChain supports Router Chains, which direct input to different chains. Routers use LLMs or rules to decide which branch to take. This allows complex decision-making workflows. Chains can be nested: a chain can contain other chains as components. Nested chains are useful for modular design.

You can think of chains as functions that transform input to output. Chains make your AI workflows reusable and composable. For example, a summarization chain can be reused across multiple projects. Chains can also handle multiple input variables. Prompt templates define which variables are needed. You must ensure that inputs match template variables. Misaligned input variables are a common source of errors. Chains can also accept dictionary inputs for complex workflows. For example, a parallel chain may expect {"text": ..., "metadata": ...}.

Chaining LLMs with different models is also possible. For example, using one model for notes and another for questions. This allows optimizing performance and cost. Chains can be debugged step by step by breaking them into intermediate components. Logging intermediate outputs helps identify where things go wrong. Chains can also include transformers or text processors before feeding into LLMs. For instance, cleaning text or splitting paragraphs.

LangChain supports custom Runnables, so you can wrap any Python function. This means chains are not limited to LLMs only. Chains can handle batch processing for multiple inputs. Parallel chains help with speed and efficiency. Using asynchronous execution can further improve performance. Chains are also useful for multi-step reasoning. Each step in the chain can represent a reasoning step. This is common in question-answering systems.

Chains are composable with agents for dynamic decision-making. Agents can use chains as tools to perform tasks. This allows flexible workflows driven by LLM reasoning. Chains can be tested using mock inputs before real deployment. This ensures each step behaves correctly. Chains can include error handling steps. For example, retrying if the LLM response is invalid. LangChain also allows callback functions to monitor chain execution. Callbacks are useful for logging or metrics collection.

Chains can also include memory components to maintain context. This is critical for multi-turn interactions. Memory allows chains to store and retrieve past outputs. You can combine memory with agents for dynamic workflows. Chains can handle text splitting for large documents. This ensures LLMs receive manageable input sizes. Chains can also aggregate results from multiple branches. For instance, combining notes and questions into a single report. LangChain supports output transformation after the chain finishes. This can include formatting, filtering, or additional parsing.

Chains can be saved and loaded using serialization. This allows you to reuse chains across projects. Chains can also be versioned for maintaining consistency. Chains improve modularity in AI workflows. Modularity reduces code duplication. Chains also allow experimenting with different models easily. You can swap LLMs without changing the overall workflow. Chains are compatible with prompt engineering techniques. For example, you can easily update prompt templates in a chain. Chains help enforce structured outputs through parsers. This is important for downstream automation tasks.

Chains can be combined with retrievers for retrieval-augmented generation (RAG). This allows chains to use external knowledge sources. Chains are essential in document QA pipelines. They allow combining retrieval, summarization, and question generation. Chains support multi-step workflows with conditional logic. This enables advanced reasoning capabilities. Chains can also preprocess data before feeding to LLMs. Preprocessing steps can include cleaning, splitting, or filtering. Chains can include postprocessing steps to format or filter outputs. This ensures consistency across applications.
"""

result = (chain.invoke({'text': text}))

print(result)
