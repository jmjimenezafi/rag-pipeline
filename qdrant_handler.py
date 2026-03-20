from qdrant_client import QdrantClient
import os


class QdrantHandler:
    def __init__(
        self,
        collection_name="rag_document_chunked",
        embedding_model="text-embedding-3-small",
    ):
        self.url = os.getenv("QDRANT_URL")
        self.api_key = os.getenv("QDRANT_API_KEY")
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        openai_module = __import__("openai")
        openai_client_cls = getattr(openai_module, "OpenAI")
        self.openai_client = openai_client_cls(
            api_key=os.getenv("OPENAI_API_KEY")
        )
        self.client = QdrantClient(url=self.url, api_key=self.api_key)

        # text-embedding-3-small => 1536, text-embedding-3-large => 3072
        self.embedding_dim = (
            3072 if embedding_model == "text-embedding-3-large" else 1536
        )

    def create_collection(self):
        existing_collections = {
            col.name for col in self.client.get_collections().collections
        }

        if self.collection_name not in existing_collections:
            self.client.recreate_collection(
                collection_name=self.collection_name,
                vectors_config={
                    # Dimension of OpenAI embeddings
                    "size": self.embedding_dim,
                    "distance": "Cosine"
                }
            )

    def embed_text(self, text):
        response = self.openai_client.embeddings.create(
            model=self.embedding_model,
            input=text
        )
        return response.data[0].embedding

    def search(self, query_embedding=None, query_text=None, top_k=5):
        if query_embedding is None:
            if not query_text:
                raise ValueError("Provide query_embedding or query_text")
            query_embedding = self.embed_text(query_text)

        # qdrant-client >= 1.7 uses query_points; older releases expose search.
        if hasattr(self.client, "query_points"):
            result = self.client.query_points(
                collection_name=self.collection_name,
                query=query_embedding,
                limit=top_k,
            )
            return result.points

        hits = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding,
            limit=top_k,
        )
        return hits
