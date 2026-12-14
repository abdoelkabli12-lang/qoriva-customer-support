from transformers import AutoModelForCausalLM
from src.data.tokenization import load_tokenizer
from src.data.formatting import format_conversation, apply_chat_template_to_conversation
import torch

def load_model():
  dtype = torch.float16 if torch.cuda.is_available() else torch.float32
  model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", device_map="auto", torch_dtype=dtype)
  return model


def generate_response(model, tokenizer, instruction):
  message = format_conversation(instruction)
  template = apply_chat_template_to_conversation(tokenizer, message, add_generation_prompt=True)
  input_ids = tokenizer(template, return_tensors="pt").input_ids.to(model.device)
  outputs = model.generate(input_ids, max_new_tokens=200, do_sample=True,temperature=0.7)
  return tokenizer.decode(outputs[0][input_ids.shape[1]:], skip_special_tokens=True)

if __name__ == "__main__":
    model = load_model()
    tokenizer = load_tokenizer()

    response = generate_response(
        model,
        tokenizer,
        "How can I track my order?"
    )

    print(response)
