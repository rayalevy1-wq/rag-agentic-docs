import asyncio
import os

from dotenv import load_dotenv
from pinecone import Pinecone
from llama_index.core import VectorStoreIndex, get_response_synthesizer
from llama_index.core.llms import ChatMessage
from llama_index.core.schema import NodeWithScore
from llama_index.core.workflow import Event, StartEvent, StopEvent, Workflow, step
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.llms.cohere import Cohere
from llama_index.vector_stores.pinecone import PineconeVectorStore

load_dotenv()

MIN_SCORE = 0.40  # מתחת לציון הזה התוצאות נחשבות חלשות

embed_model = CohereEmbedding(
    api_key=os.getenv("COHERE_API_KEY"),
    model_name="embed-multilingual-v3.0",
    input_type="search_query",
)
llm = Cohere(api_key=os.getenv("COHERE_API_KEY"), model="command-a-03-2025")

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
vector_store = PineconeVectorStore(pinecone_index=pc.Index("rag-project"))
index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)


# ---------- Events ----------
class QueryEvent(Event):
    question: str
    original: str
    top_k: int = 5
    attempt: int = 1


class RetrievedEvent(Event):
    original: str
    nodes: list[NodeWithScore]
    attempt: int


class RewriteEvent(Event):
    original: str


class ReadyEvent(Event):
    original: str
    nodes: list[NodeWithScore]


# ---------- Workflow ----------
class RagWorkflow(Workflow):

    @step
    async def validate(self, ev: StartEvent) -> QueryEvent | StopEvent:
        question = (ev.get("question") or "").strip()
        if len(question) < 3:
            return StopEvent(result={"answer": "נא לכתוב שאלה.", "sources": []})
        return QueryEvent(question=question, original=question)

    @step
    async def retrieve(self, ev: QueryEvent) -> RetrievedEvent:
        retriever = index.as_retriever(similarity_top_k=ev.top_k)
        nodes = await retriever.aretrieve(ev.question)
        return RetrievedEvent(original=ev.original, nodes=nodes, attempt=ev.attempt)

    @step
    async def evaluate(self, ev: RetrievedEvent) -> ReadyEvent | RewriteEvent | StopEvent:
        best = max((n.score or 0 for n in ev.nodes), default=0)
        print(f"[evaluate] attempt={ev.attempt}, results={len(ev.nodes)}, best score={best:.2f}")

        if best >= MIN_SCORE:
            return ReadyEvent(original=ev.original, nodes=ev.nodes)
        if ev.attempt == 1:
            return RewriteEvent(original=ev.original)
        return StopEvent(
            result={"answer": "לא נמצא מידע מספיק רלוונטי בקבצים.", "sources": []}
        )

    @step
    async def rewrite(self, ev: RewriteEvent) -> QueryEvent:
        prompt = (
            "Translate this question into English. "
            "Reply with the translation only.\n\n"
            f"Question: {ev.original}"
        )
        response = await llm.achat([ChatMessage(role="user", content=prompt)])
        english = str(response.message.content).strip()
        print(f"[rewrite] {english}")
        return QueryEvent(question=english, original=ev.original, top_k=5, attempt=2)

    @step
    async def synthesize(self, ev: ReadyEvent) -> StopEvent:
        synthesizer = get_response_synthesizer(llm=llm)
        query = f"{ev.original}\n(Answer in the same language as the question.)"
        response = await synthesizer.asynthesize(query, nodes=ev.nodes)
        sources = sorted(
            {f"{n.metadata['tool']}: {n.metadata['file_name']}" for n in ev.nodes}
        )
        return StopEvent(result={"answer": str(response), "sources": sources})


async def main():
    flow = RagWorkflow(timeout=60)
    questions = [
        "",
        "אילו טכנולוגיות משמשות בפרויקט?",
        "מה מתכון לעוגת שוקולד?",
        "איך מתקינים את המערכת?",
    ]
    for question in questions:
        print("\nQuestion:", repr(question))
        result = await flow.run(question=question)
        print(result["answer"])
        print("Sources:", result["sources"])


if __name__ == "__main__":
    asyncio.run(main())