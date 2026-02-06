from langgraph.graph import StateGraph, END
from core.state import ResearchState
from agents.supervisor import supervisor_node
from agents.researcher import researcher_node
from agents.analyst import analyst_node
from agents.fact_checker import fact_checker_node
from agents.writer import writer_node

# 1. Initialize the Graph with our State schema
workflow = StateGraph(ResearchState)

# 2. Add our "Organs" (Nodes)
workflow.add_node("supervisor", supervisor_node)
workflow.add_node("researcher", researcher_node)
workflow.add_node("analyst", analyst_node)
workflow.add_node("fact_checker", fact_checker_node)
workflow.add_node("writer", writer_node)

# 3. Define the Wiring (Intelligent Edges)
workflow.set_entry_point("supervisor")

# The Supervisor controls the flow via next_step metadata
workflow.add_conditional_edges(
    "supervisor",
    lambda state: state["next_step"],
    {
        "researcher": "researcher",
        "analyst": "analyst",
        "fact_checker": "fact_checker",
        "writer": "writer",
        "finish": END
    }
)

# After an agent finishes, it always reports back to the Supervisor for the next command
workflow.add_edge("researcher", "supervisor")
workflow.add_edge("analyst", "supervisor")
workflow.add_edge("fact_checker", "supervisor")  # ← CHANGED: Now goes back to supervisor
workflow.add_edge("writer", END)

# 5. COMPILE
# This translates the blueprint into an executable state machine.
app = workflow.compile()