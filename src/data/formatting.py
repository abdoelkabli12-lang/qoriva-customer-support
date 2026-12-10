def format_conversation(instruction, response=None, train=False) :
  if train:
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
  else:
        message = [{
    "role" : "system",
    "content": "You are QORIVA, an e-commerce customer-support assistant. Provide clear, polite, and helpful responses."
    },
    {
      "role": "user",
      "content": instruction
    }
  ]
  return message



def apply_chat_template_to_conversation(tokenizer, conversation, add_generation_prompt=False):
  template = tokenizer.apply_chat_template(conversation=conversation ,tokenize=False, add_generation_prompt=add_generation_prompt)
  return template