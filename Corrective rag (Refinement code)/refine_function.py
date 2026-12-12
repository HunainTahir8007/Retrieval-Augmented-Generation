def refine(state : State) -> State:
    q = state['question']
    context = "\n\n".join(d.page_content for d in state["docs"]).strip()
    strips = decompose_to_sentences(context)
    
    kept  : list[str] = []
    for s in strips:
        if filter_chain.invoke({"question" : q , "sentence" : s }).keep:
            kept.append(s)
        
    refined_context ="\n".join(kept).strip()
    return {
        
        "strips":strips , 
        "kept_strips" : kept ,
        "refined_context" : refined_context
        
            }
    