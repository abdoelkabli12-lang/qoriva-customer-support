from src.data.save_dataset import load_processed_dataset
from src.models.base_model import load_model
from src.data.tokenization import load_tokenizer
from src.data.split_data import split_data
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
from datasets import Dataset
from pathlib import Path
import torch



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

def configure_trainer(model, train_dataset, tokenizer, eval_dataset):
  trainer = SFTTrainer(
    model=model,
    args=SFTConfig (
      max_length=2048,
      per_device_train_batch_size=1,
      gradient_accumulation_steps=4,
      num_train_epochs=10,
      learning_rate=2e-5,
      packing=True,
      fp16=torch.cuda.is_available(),
      output_dir="models/lora",
      logging_steps=10,
      eval_strategy="epoch"
    ),
    train_dataset=train_dataset,
    processing_class=tokenizer,
    eval_dataset=eval_dataset
  )
  
  return trainer


if __name__ == "__main__":
    model = load_model()
    tokenizer = load_tokenizer()
    config = config_lora()
    model = attach_lora(model, config)
    df = load_processed_dataset("data/processed/bitext_customer_support.parquet")
    train_df, val_df, test_df = split_data(df)
    train_dataset = prepare_dataset(train_df)
    val_dataset = prepare_dataset(val_df)
    trainer = configure_trainer(model, train_dataset, tokenizer, val_dataset)
    trainer.train()
    trainer.save_model("models/lora")
    tokenizer.save_pretrained("models/lora")
