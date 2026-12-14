
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training
)
from trl import SFTTrainer, SFTConfig
from datasets import Dataset

from src.data.save_dataset import load_processed_dataset
from src.data.tokenization import load_tokenizer
from src.data.split_data import split_data

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def load_quantized_model():
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quantization_config,
        device_map="auto"
    )

    model = prepare_model_for_kbit_training(model)

    return model


def config_lora():
    return LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM"
    )


def attach_lora(model, config):
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


def prepare_dataset(df):
    return Dataset.from_pandas(df[["messages"]])


def configure_trainer(model, train_dataset, tokenizer, eval_dataset):
    return SFTTrainer(
        model=model,
        args=SFTConfig(
            max_length=2048,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            num_train_epochs=10,
            learning_rate=2e-5,
            packing=True,
            fp16=torch.cuda.is_available(),
            eval_strategy="epoch",
            output_dir="models/qlora",
            logging_steps=10
        ),
        train_dataset=train_dataset,
        processing_class=tokenizer,
        eval_dataset=eval_dataset
    )


def main():
    df = load_processed_dataset(
        "data/processed/bitext_customer_support.parquet"
    )

    train_df, val_df, test_df = split_data(df)

    tokenizer = load_tokenizer()
    model = load_quantized_model()

    model = attach_lora(model, config_lora())

    train_dataset = prepare_dataset(train_df)
    val_dataset = prepare_dataset(val_df)

    trainer = configure_trainer(
        model,
        train_dataset,
        tokenizer,
        val_dataset
    )

    trainer.train()
    trainer.save_model("models/qlora")
    tokenizer.save_pretrained("models/qlora")


if __name__ == "__main__":
    main()
