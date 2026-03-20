from qdrant_client.models import PointStruct

from qdrant_handler import QdrantHandler


class EmbeddingHandler:
    def __init__(self, qdrant_handler=None):
        self.qdrant_handler = qdrant_handler or QdrantHandler()

    def upload_chunks_to_qdrant(
        self,
        chunks,
        batch_size=32,
        progress_callback=None,
    ):
        if not chunks:
            return 0

        self.qdrant_handler.create_collection()

        uploaded = 0
        points_batch = []

        total = len(chunks)

        for index, (chunk_id, chunk_text, chunk_title) in enumerate(chunks, 1):
            embedding = self.qdrant_handler.embed_text(chunk_text)

            points_batch.append(
                PointStruct(
                    id=int(chunk_id),
                    vector=embedding,
                    payload={
                        "text": chunk_text,
                        "chunk_id": int(chunk_id),
                        "title": chunk_title,
                    },
                )
            )

            if len(points_batch) >= batch_size:
                self.qdrant_handler.client.upsert(
                    collection_name=self.qdrant_handler.collection_name,
                    points=points_batch,
                )
                uploaded += len(points_batch)
                points_batch = []

            if progress_callback:
                progress_callback(index, total)

        if points_batch:
            self.qdrant_handler.client.upsert(
                collection_name=self.qdrant_handler.collection_name,
                points=points_batch,
            )
            uploaded += len(points_batch)

        return uploaded
