"""LangGraph supervisor with a deterministic safe fallback when optional services are absent."""
def run_workflow(task, **kwargs):
    try:
        from langgraph.graph import StateGraph, END
        from typing import TypedDict, Any
        class State(TypedDict, total=False): task:str; result:Any; error:str
        def route(state):
            name=state["task"]
            if name=="analytics":
                from services.analytics_service import run_analytics
                return {"result":run_analytics(**kwargs)}
            if name=="search":
                from services.search_service import search_students
                return {"result":search_students(**kwargs)}
            if name=="prediction":
                from ml.train_model import train
                return {"result":train(**kwargs)}
            return {"error":f"Unknown supervisor task: {name}"}
        graph=StateGraph(State); graph.add_node("supervisor_node",route); graph.set_entry_point("supervisor_node"); graph.add_edge("supervisor_node",END)
        return graph.compile().invoke({"task":task})
    except ImportError:
        if task=="analytics":
            from services.analytics_service import run_analytics
            return {"result":run_analytics(**kwargs),"workflow":"deterministic fallback; install LangGraph for graph orchestration"}
        if task=="search":
            from services.search_service import search_students
            return {"result":search_students(**kwargs)}
        if task=="prediction":
            from ml.train_model import train
            return {"result":train(**kwargs)}
        return {"error":f"Unknown supervisor task: {task}"}
