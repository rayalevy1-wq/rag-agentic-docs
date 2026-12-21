import os
from dotenv import load_dotenv
from pinecone import Pinecone
from llama_index.core import VectorStoreIndex
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.llms.cohere import Cohere
from llama_index.vector_stores.pinecone import PineconeVectorStore

load_dotenv()

embed_model = CohereEmbedding(
    api_key=os.getenv("COHERE_API_KEY"),
    model_name="embed-multilingual-v3.0",
    input_type="search_query",
)
llm = Cohere(api_key=os.getenv("COHERE_API_KEY"), model="command-a-03-2025")

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
vector_store = PineconeVectorStore(pinecone_index=pc.Index("rag-project"))
index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)

query_engine = index.as_query_engine(llm=llm, similarity_top_k=5)

question = "על מה המשחק?"
response = query_engine.query(question)

print(response)
print("--- Sources ---")
for source in response.source_nodes:
    print(source.metadata["file_name"], source.score)