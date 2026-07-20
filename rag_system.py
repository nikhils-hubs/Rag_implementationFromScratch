import faiss 
from sentence_transformers import SentenceTransformer
import fitz
from google import genai
from dotenv import load_dotenv
import os
import pickle

load_dotenv()

#---------------- PHASE 1 GET FILE AND CHUNK AND STORE IT IN A VECTOR DATABASE------------------------

model = SentenceTransformer('BAAI/bge-small-en-v1.5')
client = genai.Client(
    api_key=os.getenv("GEN_AI_API_KEY")
)

def extract_text(file_path):
    document = fitz.open(file_path)
    text = ""
    for page in document:
        text += page.get_text() + "\n"
    document.close()
    return text

def chunk_text(text, chunk_size = 500, overlay = 50 ):
    start = 0 
    chunks = []
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = start + chunk_size - overlay
    return chunks


def embedding(chunks):
    vectors = model.encode(chunks)
    vectors = vectors.astype('float32')
    return vectors

def create_index(vectors):
    d=384
    Index = faiss.IndexFlatL2(d)
    Index.add(vectors)
    return Index

history = []
def make_history(user_Query,llm_response):
    MAX_NUM = 15
    history.append({
        "role": "user",
        "content": user_Query,
    })
    history.append({
        "role": "assistant",
        "content": llm_response,
    })
    if len(history) > MAX_NUM:
         del history[:2]
         
def format_history(history):
    conversation = ""
    for message in history:
        role = message['role']
        content  = message['content']
        
        if role == "user": 
            conversation +=  f"user: {content}\n"
        else:
            conversation += f"assistant: {content}\n"
    return conversation

def genai_response(user_query,context,conversation_history):
    interaction = client.interactions.create(
        model= "gemini-3.5-flash",
        system_instruction = "You are the helpfull asstistant. answer ONLY using provided context, if the answer is not in a context say 'Sorry, I couldn't found the context in provide document. Please ask only employer question'",
        input= f"Context: {context}, Question: {user_query}, conversational history: {conversation_history} "
    )
    response_genAi = interaction.output_text
    return response_genAi

if os.path.exists('employee.index'):
    index = faiss.read_index('employee.index')
    with open('chunks.pkl',"rb") as file:
        chunks = pickle.load(file)

else:
    text = extract_text("Employee-Handbook_rag.pdf")
    chunks = chunk_text(text)
    vectors = embedding(chunks)
    index = create_index(vectors)
    faiss.write_index(index,'employee.index')
    with open('chunks.pkl',"wb") as file:
        pickle.dump(chunks,file)


    
#---------------- PHASE 2 GET THE USER_QUERY AND EMBEDD IT AND SEND IT TO LLM WITH USER_QUERY ------------------

def get_response_rag():
    user_query = input("Ask Anything: ")
    query_vector = model.encode([user_query]).astype("float32")
    distance, indices = index.search(query_vector,3)
    if user_query == "exit":
        return None
    
    retrieved_chunks = []
    for i in indices[0]:
        retrieved_chunks.append(chunks[i])
    context = "\n\n".join(retrieved_chunks)
    conversation_history = format_history(history)
    final_response = genai_response(user_query,context,conversation_history)
    make_history(user_query,final_response)
    return final_response

def main():
    while True:
        print("\n")
        response_rag = get_response_rag()
        if response_rag == None:
            break
        print(response_rag)

if __name__ == "__main__":
    main()

