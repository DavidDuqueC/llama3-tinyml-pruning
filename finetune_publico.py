import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model

# 1. Cargamos el modelo YA FUSIONADO de la Fase 1
MODEL_DIR = "./llama3_2_1b_merged"
OUTPUT_DIR = "./llama3_2_1b_lora_fase2"

print(f"--> Cargando el modelo fusionado desde: {MODEL_DIR}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

has_cuda = torch.cuda.is_available()
device_map = "auto" if has_cuda else "cpu"
dtype = torch.bfloat16 if has_cuda else torch.float32

model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR,
    dtype=dtype,
    device_map=device_map
)

# 2. Configuración LoRA liviana
peft_config = LoraConfig(
    r=16,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

# 3. Cargar Dataset Público de Hugging Face (OpenPlatypus - Lógica y STEM)
print("--> Cargando dataset público OpenPlatypus...")
raw_dataset = load_dataset("garage-bAInd/OpenPlatypus", split="train")

# Seleccionar 2,500 muestras para un entrenamiento rápido y concentrado
raw_dataset = raw_dataset.select(range(2500))

# Formatear con la plantilla oficial de Llama 3
def format_and_tokenize(examples):
    texts = []
    for inst, out in zip(examples['instruction'], examples['output']):
        text = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are a helpful and precise AI assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{inst}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{out}<|eot_id|>"
        texts.append(text)
    
    return tokenizer(
        texts,
        truncation=True,
        max_length=512,
        padding=False
    )

print("--> Tokenizando dataset público...")
tokenized_dataset = raw_dataset.map(
    format_and_tokenize,
    batched=True,
    remove_columns=raw_dataset.column_names
)

# 4. Hiperparámetros de fine-tuning continuo (LR muy bajo: 1e-5)
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=2 if has_cuda else 1,
    gradient_accumulation_steps=4,
    learning_rate=1e-5,          # LR BAJO para preservar la base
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

print("--> Iniciando Fine-Tuning Continuo (Fase 2)...")
trainer.train()

print(f"--> Guardando adaptadores LoRA Fase 2 en: {OUTPUT_DIR}")
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("¡Entrenamiento de la Fase 2 completado!")
