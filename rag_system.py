import faiss 
from sentence_transformers import SentenceTransformer
import fitz
from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

#---------------- PHASE 1 GET FILE AND CHUNK AND STORE IT IN A VECTOR DATABASE------------------------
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

def embedding_model():
    Model = SentenceTransformer('BAAI/bge-small-en-v1.5')
    return Model

def embedding(chunks):
    model = embedding_model()
    vectors = model.encode(chunks)
    vectors = vectors.astype('float32')
    return vectors

def create_index(vectors):
    d=384
    Index = faiss.IndexFlatL2(d)
    Index.add(vectors)
    return Index

text = extract_text("Employee-Handbook_rag.pdf")
chunks = chunk_text(text)
vectors = embedding(chunks)
index = create_index(vectors)
    
#---------------- PHASE 2 GET THE USER_QUERY AND EMBEDD IT AND SEND IT TO LLM WITH USER_QUERY ------------------
user_query = input("Ask Anything: ")
model = embedding_model()
query_vector = model.encode([user_query]).astype('float32')
distance, indices = index.search(query_vector,3)

retrieved_chunks = []
for i in indices[0]:
    retrieved_chunks.append(chunks[i])
context = "\n\n".join(retrieved_chunks)

def generate_response_genai():
    client = genai.Client(
        api_key=os.getenv("GEN_AI_API_KEY")
    )
    interaction = client.interactions.create(
        model= "gemini-3.5-flash",
        input= f"the user asked {user_query} and context from pdf {context}"
    )
    response = interaction.output_text
    return response

    
def main():
    try:
        response = generate_response_genai()
        print(response)
    except Exception as e:
        print(e)

if __name__ == "__main__":
    main()

