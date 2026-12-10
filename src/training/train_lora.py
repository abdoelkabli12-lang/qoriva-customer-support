from src.data.save_dataset import load_processed_dataset
from src.models.base_model import load_model
from src.data.tokenization import load_tokenizer
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
from datasets import Dataset

df = load_processed_dataset("data/processed/bitext_customer_support.parquet")
model = load_model()
tokenizer = load_tokenizer()

def config_lora():
  conf_lora = LoraConfig(
    r=8, 
    lora_alpha=16, 
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
  )
  return conf_lora

def attach_lora(model, config):
  attached = get_peft_model(model, config)
  attached.print_trainable_parameters()
  return attached

def prepare_dataset(df):
  return Dataset.from_pandas(df[["messages"]])

def configure_trainer(model, train_dataset, tokenizer):
  trainer = SFTTrainer(
    model=model,
    args=SFTConfig (
      max_length=2048,
      num_train_epochs=10,
      learning_rate=2e-5,
      packing=True
    ),
    train_dataset=train_dataset,
    processing_class=tokenizer
  )
  
  return trainer
if __name__ == "__main__":
    config = config_lora()
    model = attach_lora(model, config)
    train_dataset = prepare_dataset(df)
    trainer = configure_trainer(model, train_dataset, tokenizer)