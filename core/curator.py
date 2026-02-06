from chromadb.utils import embedding_functions
from core.state import ResearchState
from core.vector_db import vector_memory  # Assumes the vector_memory instance exists

class MemoryCurator:
    """
    The Memory Management Unit (MMU): 
    Uses Semantic Search to retrieve relevant context and prunes 
    message history to prevent token overflow.
    """
    def __init__(self):
        # Access the global persistent vector store
        self.vault = vector_memory

    def get_semantic_context(self, query: str, n_results: int = 5):
        """
        Retrieves technical 'neighbors' (e.g., if query is 'Nvidia', 
        it pulls 'AMD' or 'GPU Architecture' from the history).
        """
        results = self.vault.collection.query(
            query_texts=[query],
            n_results=n_results
        )
        
        # Flatten the ChromaDB results into our standard Dict format
        semantic_snippets = []
        if results['documents']:
            for i in range(len(results['documents'][0])):
                semantic_snippets.append({
                    "content": results['documents'][0][i],
                    "source": results['metadatas'][0][i]['source']
                })
        return semantic_snippets

    def prune_history(self, messages: list, max_turns: int = 5):
        """
        Deterministic Pruning: Keeps the System Prompt and the 
        last few turns to maintain immediate logic without context bloat.
        """
        if len(messages) > max_turns + 1:
            # Preserve index 0 (System Prompt) and the most recent turns
            return [messages[0]] + messages[-(max_turns):]
        return messages

    def deduplicate_snippets(self, snippets: list):
        """
        Brutal deduplication to ensure the Analyst isn't 
        reading the same spec from three different URLs.
        """
        unique_map = {s["content"]: s for s in snippets}
        return list(unique_map.values())