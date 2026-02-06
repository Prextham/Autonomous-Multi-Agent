import ast
from langchain_core.messages import AIMessage
from core.config import claude_llm
from core.state import ResearchState

def fact_checker_node(state: ResearchState):
    """
    The Forensic Auditor: Performs a scalar audit and calculates the 
    MRFI (Multi-Factor Reliability Index) deterministically.
    Sets next_step to guide the supervisor.
    """
    # 1. Gather context from structured state
    snippets = state.get("research_snippets", [])
    # Grab the Analyst's last message content safely
    analysis = state["messages"][-1].content
    
    # 2. THE SCALAR AUDIT PROMPT
    # Logic: We force the LLM to output a parseable dictionary for deterministic scoring.
    audit_prompt = (
        f"SOURCES (Raw Evidence):\n{snippets}\n\n"
        f"REPORT TO AUDIT (Analyst Synthesis):\n{analysis}\n\n"
        "TASK: Perform a forensic audit. Rate the following criteria from 0.0 (Fail) to 1.0 (Perfect):\n"
        "1. GROUNDING: What percentage of factual claims are explicitly supported by the cited snippets?\n"
        "2. ACCURACY: To what degree are technical names, numbers, and dates free of error?\n"
        "3. RECENCY: What ratio of the data is confirmed to be from 2025-2026/latest sources?\n\n"
        "Output ONLY a Python dictionary: {'grounding': float, 'accuracy': float, 'recency': float, 'flaws': list}"
    )

    # 3. THE JUDGEMENT
    audit_raw = claude_llm.invoke(audit_prompt).content
    
    try:
        # Clean and parse using the 'Security Guard' ast.literal_eval
        clean_audit = audit_raw.replace("```python", "").replace("```", "").strip()
        audit_results = ast.literal_eval(clean_audit)
        
        # 4. DETERMINISTIC MRFI CALCULATION (Weighted Scalar Logic)
        # Weights: Grounding (40%), Accuracy (40%), Recency (20%)
        g_score = audit_results.get('grounding', 0) * 40
        a_score = audit_results.get('accuracy', 0) * 40
        r_score = audit_results.get('recency', 0) * 20
        
        total_mrfi = g_score + a_score + r_score
        flaws = audit_results.get('flaws', [])
        
    except Exception as e:
        flaws = [f"Audit Parsing Failed: {str(e)}"]
        total_mrfi = 0.0

    # 5. TRI-TIER THRESHOLD LOGIC + NEXT STEP DETERMINATION
    # Determine both the verdict and what should happen next
    current_loops = state.get("loop_count", 0)
    
    if total_mrfi >= 85:
        verdict = "PASS"
        next_action = "writer"
    elif total_mrfi >= 60:
        verdict = "NEEDS_CORRECTION"
        next_action = "analyst"  # Re-synthesize with corrections
    else:
        verdict = "FAIL_AND_RETRY"
        next_action = "researcher"  # Need fresh data
    
    # Safety override: If we've looped 3 times, force to writer
    if current_loops >= 3:
        next_action = "writer"
        verdict = f"{verdict} (Max loops reached - forcing completion)"
    
    # 6. UPDATE STATE
    # Include next_step to guide the supervisor's decision
    return {
        "mrfi_score": total_mrfi,
        "next_step": next_action,  # ← NEW: Tell supervisor where to route
        "messages": [
            AIMessage(content=f"Fact-Checker ({verdict}): MRFI Score: {total_mrfi:.1f}/100. Flaws identified: {flaws}. Routing to: {next_action}")
        ]
    }