from PIL import Image
import io

from langgraph.graph import START , END , StateGraph

graph = StateGraph(State)

graph.add_node("retrieve" , retrieve)
graph.add_node("refine" , refine)
graph.add_node("generate" , generate)

graph.add_edge(START , "retrieve")
graph.add_edge("retrieve" , "refine")
graph.add_edge("refine" , "generate")
graph.add_edge("generate", END)

workflow = graph.compile()
png = workflow.get_graph().draw_mermaid_png()
img = Image.open(io.BytesIO(png))
img.show()
res = workflow.invoke({"question" : "what is machine learning explain me in detail "})
print(res["answer"])
