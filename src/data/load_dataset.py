from datasets import load_dataset

def load_customer_support_dataset (dataset = "bitext/Bitext-customer-support-llm-chatbot-training-dataset") :
  ds = load_dataset(dataset)
  return ds

