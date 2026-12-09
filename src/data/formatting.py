from load_dataset import load_customer_support_dataset
import pandas as pd
from tokenization import load_tokenizer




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



def apply_chat_template_to_conversation(tokenizer, conversation):
  template = tokenizer.apply_chat_template(conversation=conversation ,tokenize=False, add_generation_prompt=False)
  return template