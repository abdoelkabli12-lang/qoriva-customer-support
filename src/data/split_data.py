from sklearn.model_selection import train_test_split
from src.data.load_dataset import load_customer_support_dataset
import pandas as pd

def load_data():
  ds = load_customer_support_dataset()
  df = pd.DataFrame(ds['train'])
  return df

def split_data(df):
  x_train, x_temp = train_test_split(df, shuffle=True, random_state=42, stratify=df['intent'], train_size=0.8)
  x_val, x_test = train_test_split(x_temp, shuffle=True, random_state=42, stratify=x_temp['intent'], test_size=0.5)
  return x_train, x_val, x_test