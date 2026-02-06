from langchain_core.messages import AIMessage
from core.config import logic_llm
from core.state import ResearchState
from core.curator import MemoryCurator  # NEW: The semantic bridge

# Initialize the curator
curator = MemoryCurator()

def analyst_node(state: ResearchState):
    """
    The Scholar: Uses semantic memory to retrieve technical neighbors 
    and synthesizes a high-level briefing with forensic citations.
    """
    # 1. Gather the "Raw Evidence" from the current search cycle
    current_snippets = state.get("research_snippets", [])
    
    # 2. SEMANTIC ENHANCEMENT (The Nvidia/AMD Fix)
    # We use the Curator to find related facts from the entire project history
    user_query = state["messages"][0].content
    semantic_neighbors = curator.get_semantic_context(user_query, n_results=8)
    
    # Combine and deduplicate to ensure the LLM has the full picture
    all_evidence = curator.deduplicate_snippets(current_snippets + semantic_neighbors)
    
    if not all_evidence:
        return {
            "messages": [AIMessage(content="Analyst: Insufficient data found in current results or long-term memory.")]
        }

    # 3. DATA TRANSFORMATION: Create the Audit Trail
    formatted_sources = []
    for i, snip in enumerate(all_evidence):
        source_text = f"SOURCE ID [{i}]\nURL: {snip.get('source', 'Unknown')}\nCONTENT: {snip.get('content', '')}"
        formatted_sources.append(source_text)
    
    evidence_block = "\n\n---\n\n".join(formatted_sources)

    # 4. THE SCHOLARLY SYNTHESIS PROMPT
    analysis_prompt = (
        f"User Original Request: {user_query}\n\n"
        f"Consolidated Research Data (Current + Semantic Memory):\n{evidence_block}\n\n"
        "TASK:\n"
        "1. Synthesize the above data into a professional technical briefing.\n"
        "2. MANDATORY CITATIONS: Follow every factual claim with a bracketed source ID, e.g., [Source 0].\n"
        "3. COMPETITIVE LANDSCAPE: Explicitly compare primary subjects with any discovered competitors (e.g., if researching Nvidia, include the AMD/Intel data found in memory).\n"
        "4. ADVERSARIAL ANALYSIS: Identify contradictions between sources.\n"
        "5. SUFFICIENCY CHECK: Conclude with a 'Confidence Score' (0-100).\n\n"
        "CONSTRAINTS:\n"
        "- Use ONLY the provided snippets. No external knowledge.\n"
        "- Maintain Markdown formatting for clarity."
    )

    # 5. EXECUTION & STATE UPDATE
    response = logic_llm.invoke(analysis_prompt)

    return {
        "messages": [AIMessage(content=f"Analyst: Here is the technical synthesis (enhanced by semantic memory):\n\n{response.content}")]
    }