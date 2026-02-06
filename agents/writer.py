from langchain_core.messages import AIMessage
from core.config import claude_llm
from core.state import ResearchState

def writer_node(state: ResearchState):
    """
    The Forensic Stylist: Synthesizes the final verified report.
    Fixes flaws identified by the Fact-Checker using raw source data.
    """
    # 1. SOLVING THE MESSAGE RETRIEVAL: Semantic Filtering
    analysis = ""
    audit_feedback = ""
    
    # We iterate through BaseMessage objects and check .content
    for msg in reversed(state["messages"]):
        if "Analyst:" in msg.content and not analysis:
            analysis = msg.content
        if "Fact-Checker" in msg.content and not audit_feedback:
            audit_feedback = msg.content
            
    # 2. ACCESSING THE TRUTH
    snippets = state.get("research_snippets", [])
    # Access content of the first message (the user query)
    user_query = state["messages"][0].content 

    # 3. THE GROUNDED WRITER PROMPT
    writer_prompt = (
        f"ORIGINAL QUERY: {user_query}\n\n"
        f"RAW SOURCE DATA (The Truth):\n{snippets}\n\n"
        f"DRAFT TO FIX (Analyst's Version):\n{analysis}\n\n"
        f"AUDITOR'S CRITIQUE (Fact-Checker's Flaws):\n{audit_feedback}\n\n"
        "TASK:\n"
        "You are the Lead Editor. Create the final 'Certified' report.\n"
        "1. Fix every flaw listed in the Auditor's Critique using the RAW SOURCE DATA.\n"
        "2. If the Analyst report contains a fact not in the RAW DATA, DELETE IT.\n"
        "3. Ensure the final report is authoritative, human-like, and perfectly formatted in Markdown.\n"
        "4. Keep the source citations (e.g., [Source 1]) intact and verified."
    )

    # 4. EXECUTION
    # Claude 3.5 Sonnet is used here for superior prose and instruction following.
    response = claude_llm.invoke(writer_prompt)
    final_report = response.content

    # 5. UPDATE STATE
    # We store the actual report in current_report and log the action in messages.
    return {
        "current_report": final_report,
        "messages": [AIMessage(content="Writer: Final Certified Report Generated.")]
    }