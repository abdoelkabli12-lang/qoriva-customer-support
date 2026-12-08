from transformers import AutoTokenizer



def load_tokenizer():
  tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
  return tokenizer


def inspect_tokenization(text, tokenizer):
  inputs = tokenizer(
    text,
    return_tensors="pt"
  )
  
  input_ids = inputs['input_ids']
  tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
  
  decoded = tokenizer.decode(input_ids[0], skip_special_tokens=True)
  
  return tokens, input_ids[0], decoded