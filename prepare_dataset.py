# prepare_dataset.py
from datasets import load_dataset

# Cargar dataset de instrucciones limpias
dataset = load_dataset("yahma/alpaca-cleaned", split="train")

# Seleccionar 3,000 muestras aleatorias
dataset_sub = dataset.shuffle(seed=42).select(range(3000))

# Formatear con la plantilla nativa de Llama-3 Instruct
def format_prompts(batch):
    texts = []
    for inst, inp, out in zip(batch['instruction'], batch['input'], batch['output']):
        user_content = inst + (f"\n\nContext: {inp}" if inp else "")
        formatted = (
            f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
            f"{user_content}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n"
            f"{out}<|eot_id|>"
        )
        texts.append(formatted)
    return {"text": texts}

dataset_sub = dataset_sub.map(format_prompts, batched=True)
dataset_sub.save_to_disk("./alpaca_3k_llama3")
print("Dataset de 3,000 muestras preparado correctamente.")
