from app import pdf_node

def test_pdf_node_no_query():
    state = {"query": "random unrelated question"}
    result = pdf_node(state)
    assert isinstance(result["data"], str)
