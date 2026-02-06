import chromadb
from chromadb.utils import embedding_functions

# Use the same default EF as in your Curator
default_ef = embedding_functions.DefaultEmbeddingFunction()

class ResearchMemory:
    def __init__(self, path="./research_db"):
        # This creates a folder on your desktop to keep research forever
        self.client = chromadb.PersistentClient(path=path)
        self.collection = self.client.get_or_create_collection(
            name="research_vault",
            embedding_function=default_ef
        )

    def add_snippets(self, snippets: list):
        """Standardizes snippets for vector insertion."""
        if not snippets: return
        
        self.collection.add(
            ids=[f"id_{i}_{hash(s['content'])}" for i, s in enumerate(snippets)],
            documents=[s['content'] for s in snippets],
            metadatas=[{"source": s['source']} for s in snippets]
        )

# Global instance
vector_memory = ResearchMemory()