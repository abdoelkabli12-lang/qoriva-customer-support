from load_dataset import load_customer_support_dataset
import pandas as pd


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