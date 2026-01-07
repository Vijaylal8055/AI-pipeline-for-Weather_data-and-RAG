from app import llm_node

def test_llm_response_structure():
    state = {
        "query": "What is AI?",
        "data": "Artificial Intelligence is the simulation of human intelligence."
    }
    result = llm_node(state)
    assert isinstance(result["response"], str)
    assert len(result["response"]) > 0
