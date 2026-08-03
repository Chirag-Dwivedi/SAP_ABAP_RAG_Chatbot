from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

load_dotenv()

persistant_directory = "db/chroma_database"

#Load embedding and vector store
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

db = Chroma(persist_directory=persistant_directory, embedding_function=embedding_model, collection_metadata={"hnsw:space": "cosine"})

#query = "What percentage decline in college enrollment was expected for fall 2020?"

# Create a ChatOpenAI model
model = ChatOpenAI(model="gpt-4o")

#----------------------------------------------------------------------------------------
chat_history = []

#Use chat history to reformulate Query
def reformulate_query(user_question):
    print(f"You askedL {user_question} --- ")

    if chat_history:
        messages = [
        SystemMessage(content="Given the chat history, rewrite the new question to be standalone and searchable. Just return the rewritten question."),
        ] + chat_history + [
        HumanMessage(content=user_question)
        ]
        
        result = model.invoke(messages)
        search_query = result.content.strip()
        print(f"Reformulated query: {search_query}")

    else:
        search_query = user_question
        print("No chat history found. Using the original question as the search query.")



#-----------------------------------------------------------------------------------------

    retriever = db.as_retriever(search_kwargs={"k": 5})

    relevant_docs = retriever.invoke(search_query)

    print(f"Query: {search_query}")

    print("--- Context ---")
    for i, doc in enumerate(relevant_docs, 1):
        print(f"Document {i}:\n{doc.page_content}\n")


    # Combine the query and the relevant document contents
    combined_input = f"""Based on the following documents, please answer this question: {search_query}

    Documents:
    {chr(10).join([f"- {doc.page_content}" for doc in relevant_docs])}

    Please provide a clear, helpful answer using only the information from these documents. If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents."
    """



    # Define the messages for the model
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content=combined_input),
    ]

    # Invoke the model with the combined input
    result = model.invoke(messages)
    answer = result.content

    # Step 5: Remember this conversation
    chat_history.append(HumanMessage(content=search_query))
    chat_history.append(AIMessage(content=answer))
    
    #print(f"Answer: {answer}")
    return answer

def start_chat():
    print("Welcome to the RAG Chatbot! Type 'exit' to quit.")
    while True:
        user_question = input("\nYour Query: ")
        if user_question.lower() == 'exit':
            print("Exiting the chat. Goodbye!")
            break
        answer = reformulate_query(user_question)
        print(f"Bot: {answer}\n")


if __name__ == "__main__":
    start_chat()