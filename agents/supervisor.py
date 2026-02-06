from langchain_core.messages import HumanMessage, SystemMessage
from core.config import claude_llm
from core.state import ResearchState
from pydantic import BaseModel, Field

# The members of our team that the supervisor can call
members = ["researcher", "analyst", "fact_checker", "writer"]

# Pydantic model for structured output
class SupervisorDecision(BaseModel):
    """Decision model for supervisor routing"""
    next_agent: str = Field(
        description="The next agent to call. Must be one of: researcher, analyst, fact_checker, writer, or finish"
    )
    reasoning: str = Field(
        description="Brief explanation of why this agent was chosen"
    )

# The system prompt defines the Supervisor's "personality" and rules
system_prompt = (
    "You are a supervisor tasked with managing a research project between the following workers: {members}. "
    "Given the user request and conversation history, decide which worker should act next.\n\n"
    "DECISION RULES:\n"
    "- Start with 'researcher' if no data has been gathered yet\n"
    "- Use 'analyst' after research is complete to synthesize findings\n"
    "- Use 'fact_checker' after analyst creates a report\n"
    "- Use 'writer' after fact-checker approves (MRFI ≥85) or for final polish\n"
    "- Use 'finish' only when a final report exists and quality is verified\n\n"
    "Each worker will perform a task and respond with their results. "
    "Analyze the conversation history to understand what has been completed and what's needed next."
)

def supervisor_node(state: ResearchState):
    """
    The Brain: Decides who goes next based on the shared state.
    Uses structured output to ensure reliable routing.
    """
    # 1. Prepare the system prompt with the list of members
    prompt = system_prompt.format(members=", ".join(members))
    
    # 2. Build the message chain
    messages = [SystemMessage(content=prompt)] + state["messages"]
    
    # 3. Add explicit routing instruction as the final message
    routing_instruction = (
        f"Based on the conversation above, decide the next step.\n"
        f"Valid options: {', '.join(members)}, or 'finish'.\n"
        f"Current loop count: {state.get('loop_count', 0)}/3\n"
        f"Current MRFI score: {state.get('mrfi_score', 0)}/100"
    )
    messages.append(HumanMessage(content=routing_instruction))
    
    # 4. Use structured output to ensure valid agent name
    structured_llm = claude_llm.with_structured_output(SupervisorDecision)
    
    try:
        response = structured_llm.invoke(messages)
        next_step = response.next_agent.lower().strip()
        
        # 5. Validate the response
        valid_options = members + ["finish"]
        if next_step not in valid_options:
            # Fallback logic based on state
            if state.get("loop_count", 0) >= 3 or state.get("mrfi_score", 0) >= 85:
                next_step = "writer"
            elif state.get("research_snippets"):
                next_step = "analyst"
            else:
                next_step = "researcher"
        
        # Optional: Print reasoning for debugging
        print(f"🧠 Supervisor Reasoning: {response.reasoning}")
        
    except Exception as e:
        # Fallback if structured output fails
        print(f"⚠️ Supervisor structured output failed: {e}. Using fallback logic.")
        if state.get("current_report"):
            next_step = "finish"
        elif state.get("mrfi_score", 0) >= 85:
            next_step = "writer"
        elif state.get("research_snippets"):
            next_step = "analyst"
        else:
            next_step = "researcher"
    
    # 6. Update the 'next_step' in our shared memory
    return {"next_step": next_step}