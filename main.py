import uuid
from langchain_core.messages import HumanMessage
from core.graph import app

def run_research_task(query: str):
    """
    Initializes the research engine with a user query and 
    streams the agentic workflow in real-time.
    """
    
    # 1. Initialize State
    # We provide a unique thread_id if you want to use persistence later
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    
    initial_state = {
        "messages": [HumanMessage(content=query)],
        "research_snippets": [],
        "current_report": "",
        "mrfi_score": 0.0,
        "loop_count": 0,
        "next_step": ""
    }

    print(f"\n{'='*50}")
    print(f"🚀 STARTING RESEARCH: {query}")
    print(f"{'='*50}\n")

    # 2. Stream the Graph Execution
    # Using stream allows you to see the agents thinking in real-time
    for event in app.stream(initial_state, config):
        for node_name, output in event.items():
            print(f"\n[NODE]: {node_name.upper()}")
            
            # Log the logic message from the agent
            if "messages" in output and output["messages"]:
                last_msg = output["messages"][-1].content
                print(f"💬 {last_msg}")
            
            # Log specific metrics if they were updated
            if "mrfi_score" in output:
                print(f"📊 MRFI Score Updated: {output['mrfi_score']}/100")
            
            if "loop_count" in output:
                print(f"🔄 Loop Count: {output['loop_count']}/3")
            
            # Log the final report if the writer just finished
            if "current_report" in output and output["current_report"]:
                print(f"\n{'*'*50}")
                print("📄 FINAL CERTIFIED REPORT:")
                print(output["current_report"])
                print(f"{'*'*50}\n")

if __name__ == "__main__":
    # Test with your Nvidia/AMD scenario
    user_input = "Analyze the 2026 outlook for Nvidia Blackwell vs AMD MI series GPUs."
    run_research_task(user_input)