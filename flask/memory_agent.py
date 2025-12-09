from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from sentence_transformers import SentenceTransformer
import uuid

class MemoryAgent:
    def __init__(self, qdrant_url="http://localhost:6333", collection_name="chat_memory"):
        self.client = QdrantClient(url=qdrant_url)
        self.collection_name = collection_name
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self._init_collection()

    def _init_collection(self):
        if self.collection_name not in [c.name for c in self.client.get_collections().collections]:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=384, distance=Distance.COSINE)
            )

    def add_message(self, role, content):
        embedding = self.model.encode(content).tolist()
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={"role": role, "content": content}
        )
        self.client.upsert(collection_name=self.collection_name, points=[point])

    def search_memory(self, query, top_k=3):
        embedding = self.model.encode(query).tolist()
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=embedding,
            limit=top_k
        )
        return [r.payload["content"] for r in results]
