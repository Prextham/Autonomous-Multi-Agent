import ast
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import AIMessage
from core.config import fast_llm
from core.state import ResearchState
from core.vector_db import vector_memory # NEW: Import the persistent storage

# 1. Initialize the Search Tool
search_tool = TavilySearchResults(k=5)

def researcher_node(state: ResearchState):
    """
    The Strategist: Analyzes intent, generates a 3-point search plan, 
    hunts for data, and archives results to the Vector DB for semantic recall.
    """
    # DETERMINISTIC GUARD: Increment loop count
    current_loops = state.get("loop_count", 0) + 1
    
    # Peek at the most recent command in the message history
    user_query = state["messages"][-1].content
    
    # A. STRATEGIC EXPANSION
    reframing_prompt = (
        f"Analyze this research request: '{user_query}'\n\n"
        "Generate exactly 3 search queries to find the most recent (2026) data.\n"
        "Include:\n"
        "1. Direct answer search\n"
        "2. Emerging competitors or SOTA alternatives (e.g., SSMs vs LLMs)\n"
        "3. Recent technical benchmarks or research papers\n\n"
        "Return ONLY a Python list of strings wrapped in triple hashes like this:\n"
        "### ['query1', 'query2', 'query3'] ###"
    )
    
    plan_raw = fast_llm.invoke(reframing_prompt).content
    
    # B. SANITIZATION & SECURITY
    try:
        if "###" in plan_raw:
            clean_plan = plan_raw.split("###")[1].strip()
        else:
            clean_plan = plan_raw.replace("```python", "").replace("```", "").strip()
        
        search_queries = ast.literal_eval(clean_plan)
        if not isinstance(search_queries, list):
            search_queries = [user_query]
    except (ValueError, SyntaxError, IndexError):
        search_queries = [user_query]

    # C. THE HUNT
    all_snippets = []
    for query in search_queries:
        results = search_tool.invoke(query)
        for res in results:
            all_snippets.append({
                "content": res["content"],
                "source": res.get("url", "Unknown Source")
            })

    # D. BRUTAL DEDUPLICATION
    unique_map = {s["content"]: s for s in all_snippets}
    unique_snippets = list(unique_map.values())

    # E. NEW: PERSISTENT ARCHIVING (The ChromaDB Integration)
    # We save these to the 'vault' so the Memory Curator can perform semantic search later.
    if unique_snippets:
        vector_memory.add_snippets(unique_snippets)

    # F. UPDATE STATE
    return {
        "research_snippets": unique_snippets,
        "loop_count": current_loops,
        "messages": [AIMessage(content=f"Researcher: Executed 3-point strategy and archived {len(unique_snippets)} snippets to memory.")]
    }