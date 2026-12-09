from pathlib import Path
import pandas as pd
from load_dataset import load_customer_support_dataset
from preprocessing import dataset_to_df, preprocess_data

def save_processed_dataset(df, path):
  pth = Path(path)
  pth.mkdir(exist_ok=True)
  file = "bitext_customer_support.parquet"
  df.to_parquet(pth/file)