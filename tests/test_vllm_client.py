from unittest.mock import Mock, patch
from src.inference.vllm_inference import VLLMSettings, build_messages, chat_completion

def test_build_messages_keeps_history_and_system_prompt():
    messages = build_messages([{"role": "user", "content": "Where is my order?"}], "Can you help?")
    assert messages[0]["role"] == "system"
    assert messages[-1] == {"role": "user", "content": "Can you help?"}

@patch("src.inference.vllm_inference.requests.post")
def test_chat_completion_parses_openai_response(post):
    response = Mock(); response.json.return_value = {"choices": [{"message": {"content": "Your order is on its way."}}]}
    post.return_value = response
    answer = chat_completion([], "Track order", settings=VLLMSettings(base_url="http://test/v1"))
    assert answer == "Your order is on its way."
    assert post.call_args.kwargs["json"]["model"] == "qoriva-lora"
