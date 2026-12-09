from load_dataset import load_customer_support_dataset
from normalization import apply_norm
from formatting import format_conversation, apply_chat_template_to_conversation
from tokenization import load_tokenizer
import pandas as pd
from pathlib import Path
from save_dataset import save_processed_dataset, load_processed_dataset

def load_dataset():
  ds = load_customer_support_dataset()
  return ds
def dataset_to_df(ds):
  df = pd.DataFrame(ds['train'])
  return df

def preprocess_data(df):
  norm_df = apply_norm(df)
  
  message = norm_df.apply(lambda x: format_conversation(x['instruction'], x['response']), axis=1)
  norm_df['messages'] = message
  
  tokenizer = load_tokenizer()
  
  text = norm_df.apply(lambda x: apply_chat_template_to_conversation(tokenizer, x['messages']), axis=1)
  norm_df['text'] = text
  
  return norm_df

def save_dataset():
  ds = load_dataset()
  df = dataset_to_df(ds)
  processed = preprocess_data(df)
  save_processed_dataset(processed, "data/processed")
  return processed

def main():
    path = Path("data/processed/bitext_customer_support.parquet")

    if path.exists():
        df = load_processed_dataset(path)
    else:
        df = save_dataset()

    return df


if __name__ == "__main__":
    df = main()