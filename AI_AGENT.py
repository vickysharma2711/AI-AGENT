from langchain_community.document_loaders import TextLoader,PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.embeddings import OpenAIEmbeddings

from langchain.schema.runnable import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda

loader = PyPDFLoader("rag_implement.pdf")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(documents)

from langchain_core.embeddings import OpenAIEmbeddings

embeddings = OpenAIEmbeddings()  
vectorstore = FAISS.from_documents(chunks, embeddings)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

llm = ChatGroq(
    api_key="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",
    model="meta-llama/llama-4-maverick-17b-128e-instruct"
)

answer_prompt = PromptTemplate(
    input_variables=["query", "context"],
    template="Answer the question based on the following context:\n{context}\n\nQuestion: {query}"
)

explanation_prompt = PromptTemplate(
    input_variables=["answer"],
    template="Explain the following answer in simple words:\n{answer}"
)

parser = StrOutputParser()

def retrieve_docs(input):
    docs = retriever.get_relevant_documents(input["query"])
    context = "\n".join([doc.page_content for doc in docs])
    sources = [doc.metadata.get("source", "Unknown") for doc in docs]
    return {"query": input["query"], "context": context, "sources": sources}

retriever_runnable = RunnableLambda(retrieve_docs)

answer_chain = answer_prompt | llm | parser


explanation_chain = RunnableSequence(
    RunnableLambda(lambda input: {"answer": input}), 
    explanation_prompt | llm | parser
)

parallel_chain = RunnableParallel({
    "answer": answer_chain,
    "explanation": explanation_chain,
    "sources": RunnableLambda(lambda input: input["sources"])
})

final_agent = retriever_runnable | parallel_chain

query = {"query": "Explain RAG in AI and how it works."}
result = final_agent.invoke(query)

print(result)
