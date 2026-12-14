from pathlib import Path
import pandas as pd

def save_processed_dataset(df, path):
  pth = Path(path)
  pth.mkdir(parents=True, exist_ok=True)
  file = "bitext_customer_support.parquet"
  df.to_parquet(pth/file)
  
  
def load_processed_dataset(path):
  df = pd.read_parquet(path)
  return df
