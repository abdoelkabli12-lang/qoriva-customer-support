from transformers import AutoModelForCausalLM

def load_model():
  model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", device_map="auto")
  return model
