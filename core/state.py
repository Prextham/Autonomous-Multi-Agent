import operator
from typing import Annotated, List, TypedDict, Dict, Optional
from langchain_core.messages import BaseMessage

class ResearchState(TypedDict):
    # 1. Conversation History
    # Must store BaseMessage objects (HumanMessage, AIMessage) to maintain 
    # LangGraph compatibility and model context.
    messages: Annotated[List[BaseMessage], operator.add]
    
    # 2. Structured Knowledge Base
    # Storing as List[Dict] allows us to track 'content', 'source_url', and 'relevance_score'.
    # This prevents the 'source tagging' failure in your previous Analyst node.
    research_snippets: Annotated[List[Dict[str, str]], operator.add]
    
    # 3. Artifacts
    current_report: str
    
    # 4. Deterministic Metrics (The Circuit Breaker)
    # mrfi_score: Multi-Factor Reliability Index (0.0 - 100.0)
    # loop_count: Prevents infinite loops/hallucinations.
    mrfi_score: float
    loop_count: int
    
    # 5. The Routing Logic
    # Holds the name of the next node or 'FINISH'.
    next_step: str