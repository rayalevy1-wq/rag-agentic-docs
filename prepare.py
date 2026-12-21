import os
from dotenv import load_dotenv
from pinecone import Pinecone
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.vector_stores.pinecone import PineconeVectorStore

load_dotenv()

SOURCES = {
    "kiro": "kiro-steering",
    "claude_code": "claude-code-md",
}

# Loading + Chunking
nodes = []
parser = MarkdownNodeParser()

for tool, folder in SOURCES.items():
    reader = SimpleDirectoryReader(
        input_dir=folder,
        required_exts=[".md"],
        recursive=True,
        exclude_hidden=False,
    )
    documents = reader.load_data()
    tool_nodes = parser.get_nodes_from_documents(documents)
    for i, node in enumerate(tool_nodes):
        node.metadata["tool"] = tool
        node.id_ = f"{tool}-{i}"
    print(tool, "->", len(documents), "files,", len(tool_nodes), "chunks")
    nodes.extend(tool_nodes)

# Embedding
embed_model = CohereEmbedding(
    api_key=os.getenv("COHERE_API_KEY"),
    model_name="embed-multilingual-v3.0",
    input_type="search_document",
)

# Saving
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
pc.Index("rag-project").delete(delete_all=True)

vector_store = PineconeVectorStore(pinecone_index=pc.Index("rag-project"))
storage_context = StorageContext.from_defaults(vector_store=vector_store)

VectorStoreIndex(nodes, storage_context=storage_context, embed_model=embed_model)

print("Saved:", len(nodes))