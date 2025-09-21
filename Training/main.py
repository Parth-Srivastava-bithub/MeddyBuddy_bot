from fastapi import FastAPI
from langchain.prompts import ChatPromptTemplate
from pydantic import BaseModel
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import LLMChain
import requests
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from fastapi.middleware.cors import CORSMiddleware
import faiss

# --- 1. App & Middleware Setup ---
load_dotenv()

app = FastAPI(
    swagger_ui_parameters={"syntaxHighlight": {"theme": "obsidian"}}
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 2. Configuration & Global Variables ---
MAX_STORE = 40
groq_api_key = os.getenv("GROQ_API_KEY")
cerebras_api_key = os.getenv("CEREBRAS_API_KEY")

# In-memory log for conversations
conversation_log = []

# --- 3. AI/LLM Initialization ---
llm = ChatGroq(
    temperature=0,
    groq_api_key=groq_api_key,
    model_name="llama-3.1-8b-instant"
)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# --- 4. In-memory Vector Stores ---
# Initialize with some dummy text to establish the dimension
anxiety_store = FAISS.from_texts(['Hi, I am your anxiety buddy'], embeddings)
anxiety_vent_store = FAISS.from_texts(['Hi, I am your listener just listening you'], embeddings)
normal_chat_store = FAISS.from_texts(['Hi, I am your frnd'], embeddings)
normal_deep_chat_store = FAISS.from_texts(['Hi, I am your frnd good in deep talks'], embeddings)

# --- 5. Helper Functions ---
def manage_faiss(store: FAISS):
    """Removes the oldest entries from the FAISS store (both docstore and vectors) if it exceeds MAX_STORE."""
    if hasattr(store, "index_to_docstore_id") and len(store.index_to_docstore_id) > MAX_STORE:
        # This logic is complex and can lead to errors. A simpler approach is to re-create the index periodically.
        # For now, leaving the original logic but it's a candidate for refactoring.
        oldest_ids_to_remove = list(store.index_to_docstore_id.values())[:10]
        store.delete(oldest_ids_to_remove)


MAX_LOG_SIZE = 100  # max logs to keep in memory

def append_conversation_log(entry: dict):
    """Append entry to conversation log and trim if it exceeds MAX_LOG_SIZE"""
    conversation_log.append(entry)
    if len(conversation_log) > MAX_LOG_SIZE:
        # Remove oldest entries to maintain the size limit
        del conversation_log[:len(conversation_log) - MAX_LOG_SIZE]


# --- 6. API Endpoints ---
@app.get('/')
def first_view():
    return {"message": "API is running."}

@app.post("/clear_all_data")
def clear_all_data():
    """
    Clears conversation logs and re-initializes FAISS vector stores to an empty state.
    """
    global conversation_log, anxiety_store, anxiety_vent_store
    
    # 1️⃣ Clear conversation log
    conversation_log = []

    # 2️⃣ Clear FAISS stores
    try:
        # Get the embedding dimension from the model by embedding a dummy text
        embedding_dim = len(embeddings.embed_query("dimension_check"))

        # Create new, empty FAISS indexes with the correct dimension
        empty_anxiety_index = faiss.IndexFlatL2(embedding_dim)
        empty_vent_index = faiss.IndexFlatL2(embedding_dim)

        # Re-initialize the FAISS LangChain wrappers with the empty indexes
        anxiety_store = FAISS(
            embedding_function=embeddings.embed_query,
            index=empty_anxiety_index,
            docstore={}, # Empty docstore
            index_to_docstore_id={} # Empty mapping
        )
        anxiety_vent_store = FAISS(
            embedding_function=embeddings.embed_query,
            index=empty_vent_index,
            docstore={},
            index_to_docstore_id={}
        )

        return {"status": "success", "message": "All conversation logs and FAISS memory cleared."}

    except Exception as e:
        print(f"Error during data clearing: {e}")
        # Depending on desired behavior, you might want to handle this more gracefully
        # For now, we'll return an error status
        return {"status": "error", "message": f"An error occurred: {e}"}


class AnxietyRequest(BaseModel):
    query: str
    character: str = "Friend"

@app.post('/anxiety')
def anxiety_buddy_with_characters(request: AnxietyRequest):
    query = request.query
    character = request.character

    system_prompt = f"You are a {character} supportive frnd of user"

    docs = anxiety_store.similarity_search(query, k=3)
    memory_context = "\n".join([d.page_content for d in docs])

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt + "\nConversation memory:\n" + memory_context),
        ("human", "{query}")
    ])
    chain = prompt | llm
    response = chain.invoke({'query': query})
    
    # Store in conversation log and FAISS memory
    append_conversation_log({"user": query, "bot": response.content})
    anxiety_store.add_texts([f"User: {query}", f"Bot: {response.content}"])
    manage_faiss(anxiety_store)
    
    return {"character": character, "user_input": query, "reply": response.content}


class VentRequest(BaseModel):
    vent: str
    character: str
    

@app.post('/vent')
def venting(request: VentRequest):
    vent_text = request.vent
    character = request.character

    system_prompt = f"You are {character} and silently listening to the user's vent. Only give a very short, empathetic summary and support. No questions or back-and-forth."

    docs = anxiety_vent_store.similarity_search(vent_text, k=2)
    memory_context = '\n'.join([d.page_content for d in docs])

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt + "\nConversation memory:\n" + memory_context),
        ("human", "{vent}")
    ])
    chain = prompt | llm
    response = chain.invoke({'vent': vent_text})
    
    # Store in conversation log and FAISS memory
    append_conversation_log({"user": vent_text})
    anxiety_vent_store.add_texts([f"User: {vent_text}", f"Bot: {response.content}"])
    manage_faiss(anxiety_vent_store)

    return {"character": character, "user_input": vent_text, "reply": response.content}


class DeepAnxietyClass(BaseModel):
    query: str
    character: str

@app.post("/deepanxiety")
def deep_think_anxiety(request: DeepAnxietyClass):
    query = request.query
    character = request.character
    
    system_prompt_cerebras = """
    You are an assistant that only analyzes the user's input and converts it into a structured JSON format.
    Do not add any explanations or comments. Return only JSON with keys: text, feelings, emotions, intensity, topics, character and keep character input as it is dont summarize the character input.
    """

    url = "https://api.cerebras.ai/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {cerebras_api_key}"
    }
    data = {
        "model": "llama3.1-8b",
        "messages": [
            {
            "role": "system",
            "content": f"Character: {character}\nSystem prompt: {system_prompt_cerebras}\nUser query: {query}"
            }
        ],
        "max_completion_tokens": 2000,
        "temperature": 0.7,
        "top_p": 0.8
    }
    resp = requests.post(url, headers=headers, json=data)
    resp.raise_for_status()
    json_response = resp.json()
    full_response = json_response["choices"][0]["message"]["content"]

    rate_limits = {
        "requests_per_day": resp.headers.get("x-ratelimit-limit-requests-day"),
        "tokens_per_minute": resp.headers.get("x-ratelimit-limit-tokens-minute"),
    }

    docs = anxiety_store.similarity_search(query, k=3)
    memory_context = "\n".join([d.page_content for d in docs])

    prompt_template = ChatPromptTemplate.from_messages([
        ("system", "You are a supportive friend. User's anxiety state in JSON: {user_json}\nRelevant context:\n{memory_context}"),
        ("human", "{user_query}")
    ])
    chain = LLMChain(prompt=prompt_template, llm=llm)
    reply = chain.run({
        "user_json": full_response,
        "user_query": query,
        "memory_context": memory_context
    })
    
    # Store in conversation log and FAISS memory
    append_conversation_log({"user": query})
    anxiety_store.add_texts([f"User: {query}", f"Bot: {reply}"])
    manage_faiss(anxiety_store)

    return {
        "user_input": query,
        "json_emotions": full_response,
        "memory_context": memory_context,
        "reply": reply,
        "rate_limits_deep_anxiety": rate_limits
    }


class DeepAnxietyVent(BaseModel):
    vent: str
    character : str

@app.post('/deepanxietyvent')
def deep_vent_anxiety(request: DeepAnxietyVent):
    vent = request.vent
    character = request.character


    system_prompt_cerebras = """
    You are an assistant that only analyzes the user's input and converts it into a structured JSON format.
    Do not add any explanations or comments. Return only JSON with keys: text, feelings, emotions, intensity, topics, character and keep chracter input as it is dont summarize the character input.
    """

    url = "https://api.cerebras.ai/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {cerebras_api_key}"
    }
    data = {
        "model": "llama3.1-8b",
        "messages": [
            {
            "role": "system",
            "content": f"Character: {character}\nSystem prompt: {system_prompt_cerebras}\nUser vent: {vent}"
            }
        ],
        "max_completion_tokens": 2000,
        "temperature": 0.7,
        "top_p": 0.8
    }
    resp = requests.post(url, headers=headers, json=data)
    resp.raise_for_status()
    json_response = resp.json()
    full_response = json_response["choices"][0]["message"]["content"]

    rate_limits = {
        "requests_per_day": resp.headers.get("x-ratelimit-limit-requests-day"),
        "tokens_per_minute": resp.headers.get("x-ratelimit-limit-tokens-minute"),
    }

    docs = anxiety_vent_store.similarity_search(vent, k=2)
    memory_context = "\n".join([d.page_content for d in docs])

    prompt_template = ChatPromptTemplate.from_messages([
        ("system", "You are a supportive friend. User's anxiety state in JSON: {user_json}\nRelevant context:\n{memory_context} you are just here to listen ur frnd because right now ur frnd is in venting mood just venting so ur task is to just listen no back and forth questions"),
        ("human", "{user_query}")
    ])
    chain = LLMChain(prompt=prompt_template, llm=llm)
    reply = chain.run({
        "user_json": full_response,
        "user_query": vent,
        "memory_context": memory_context
    })
    
    # Store in conversation log and FAISS memory
    append_conversation_log({"user": vent})
    anxiety_vent_store.add_texts([f"User: {vent}", f"Bot: {reply}"])
    manage_faiss(anxiety_vent_store)

    return {
        "user_vent": vent,
        "json_emotions": full_response,
        "memory_context": memory_context,
        "reply": reply,
        "rate_limits_deep_anxiety": rate_limits
    }

class Normal_Chat(BaseModel):
    query: str
    character: str

@app.post('/normal_talk')

def normal_talk(request: Normal_Chat):
    query = request.query
    character = request.character

    system_prompt = f"You are a {character} talketive frnd of user always funny and talketive"

    docs = normal_chat_store.similarity_search(query, k = 3)
    memory_context = "\n".join([d.page_content for d in docs])
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt + "\nConversation memory:\n" + memory_context, "use this memory for context not for ouput so dont repeat same line from memory into ur output, instead try to bring new stuff related to past"),
        ("human", "{query}")
    ])

    chain = prompt | llm
    response = chain.invoke({'query': query})
    
    append_conversation_log({"user": query, "bot": response.content})
    normal_chat_store.add_texts([f"User: {query}", f"Bot: {response.content}"])
    manage_faiss(normal_chat_store)
    return {"character": character, "user_input": query, "reply": response.content}


@app.post('/deep_talk')

def normal_deep_talk(request: Normal_Chat):
    query = request.query
    character = request.character


    system_prompt_cerebras = """
        You are an assistant that only analyzes the user's input and converts it into a structured JSON format.
        Do not add any explanations or comments. Return only JSON with keys: text, feelings, emotions, intensity, topics, character and keep character input as it is dont summarize the character input.
    """

    
    url = "https://api.cerebras.ai/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {cerebras_api_key}"
    }
    data = {
        "model": "llama3.1-8b",
        "messages": [
            {
            "role": "system",
            "content": f"Character: {character}\nSystem prompt: {system_prompt_cerebras}\nUser query: {query}"
            }
        ],
        "max_completion_tokens": 2000,
        "temperature": 0.7,
        "top_p": 0.8
    }

    resp = requests.post(url, headers=headers, json=data)
    resp.raise_for_status()
    json_response = resp.json()
    full_response = json_response["choices"][0]["message"]["content"]

    rate_limits = {
        "requests_per_day": resp.headers.get("x-ratelimit-limit-requests-day"),
        "tokens_per_minute": resp.headers.get("x-ratelimit-limit-tokens-minute"),
    }

    docs = normal_deep_chat_store.similarity_search(query, k=3)
    memory_context = "\n".join([d.page_content for d in docs])

    prompt_template = ChatPromptTemplate.from_messages([
        ("system", "You are a what this json format character section telling u. User's normal state in JSON: {user_json}\nRelevant context:\n{memory_context} atlast always be playfull and talketive"),
        ("human", "{user_query}")
    ])
    chain = LLMChain(prompt=prompt_template, llm=llm)
    reply = chain.run({
        "user_json": full_response,
        "user_query": query,
        "memory_context": memory_context
    })
    append_conversation_log({"user": query})
    normal_deep_chat_store.add_texts([f"User: {query}", f"Bot: {reply}"])
    manage_faiss(normal_deep_chat_store)
    return {
        "user_input": query,
        "json_emotions": full_response,
        "memory_context": memory_context,
        "reply": reply,
        "rate_limits_deep_anxiety": rate_limits
    }
