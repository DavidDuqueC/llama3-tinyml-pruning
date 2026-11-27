import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model

PRUNED_MODEL_DIR = "./llama3_2_1b_pruned"
OUTPUT_DIR = "./llama3_2_1b_lora"

print(f"--> Cargando el modelo podado desde: {PRUNED_MODEL_DIR}")
tokenizer = AutoTokenizer.from_pretrained(PRUNED_MODEL_DIR)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# Detección automática de aceleración
has_cuda = torch.cuda.is_available()
device_map = "auto" if has_cuda else "cpu"
dtype = torch.bfloat16 if has_cuda else torch.float32

model = AutoModelForCausalLM.from_pretrained(
    PRUNED_MODEL_DIR,
    dtype=dtype,
    device_map=device_map
)

# Configuración de LoRA abarcando capas de Atención y MLP (clave para sanar la poda)
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

# Cargar y tokenizar el dataset de 3,000 muestras
raw_dataset = load_from_disk("./alpaca_3k_llama3")

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=512,
        padding=False
    )

print("--> Tokenizando dataset...")
tokenized_dataset = raw_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=raw_dataset.column_names
)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=2 if has_cuda else 1,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    logging_steps=10,
    num_train_epochs=1,
    fp16=False,
    bf16=has_cuda,
    save_strategy="epoch",
    optim="adamw_torch"
)

trainer = Trainer(
    model=model,
    train_dataset=tokenized_dataset,
    args=training_args,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
)

print("--> Iniciando Fine-Tuning de recuperación con 3,000 muestras...")
trainer.train()

print(f"--> Guardando adaptadores LoRA en: {OUTPUT_DIR}")
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("¡Fine-Tuning completado exitosamente!")
