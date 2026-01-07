from app import weather_node

def test_weather_node_missing_key(monkeypatch):
    monkeypatch.setenv("OPENWEATHER_API_KEY", "")
    state = {"query": "weather in Bangalore"}
    result = weather_node(state)
    assert "missing" in result["data"].lower()
