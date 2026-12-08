from load_dataset import load_customer_support_dataset
import pandas as pd
from tokenization import load_tokenizer


ds = load_customer_support_dataset()
df = pd.DataFrame(ds['train'])

def format_conversation(instruction, response) :
  message = [{
  "role" : "system",
  "content": "You are QORIVA, an e-commerce customer-support assistant. Provide clear, polite, and helpful responses."
  },
  {
    "role": "user",
    "content": instruction
  },
  {
    "role": "assistant",
    "content": response
  }
]
  return message

message = df.apply(lambda x: format_conversation(x['instruction'], x['response']), axis=1)
df['messages'] = message



def apply_chat_template_to_conversation(tokenizer, conversation):
  template = tokenizer.apply_chat_template(conversation=conversation ,tokenize=False, add_generation_prompt=False)
  return template
  
  
tokenizer = load_tokenizer()
text = df.apply(lambda x: apply_chat_template_to_conversation(tokenizer, x['messages']), axis=1)

df['text'] = text
