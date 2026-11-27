import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "./llama3_2_1b_merged"
LORA_DIR = "./llama3_2_1b_lora_fase2"
OUTPUT_DIR = "./llama3_2_1b_v2_merged"

print("--> Cargando modelo base y adaptadores Fase 2...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16, device_map="cpu")

model = PeftModel.from_pretrained(base_model, LORA_DIR)
print("--> Fusionando pesos...")
merged_model = model.merge_and_unload()

print(f"--> Guardando nuevo modelo fusionado en: {OUTPUT_DIR}")
merged_model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("¡Fusión v2 completada exitosamente!")
