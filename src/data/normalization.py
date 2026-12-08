import re

def normalize_basic(text: str) -> str :
  text = text.strip()
  rex = re.compile(r'\s{2,}')
  text = rex.sub(' ', text)
  return text


def apply_norm (df):
  df = df.copy()
  df['instruction'] = df['instruction'].apply(normalize_basic)
  df['response'] = df['response'].apply(normalize_basic)
  return df