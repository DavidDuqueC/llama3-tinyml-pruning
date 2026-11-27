import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Apuntar a la carpeta del modelo podado usado durante el fine-tuning
base_model_id = "./llama3_2_1b_pruned"
adapter_dir = "./llama3_2_1b_lora"

tokenizer = AutoTokenizer.from_pretrained(base_model_id)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    dtype=torch.bfloat16,
    device_map="auto"
)

# Cargar los pesos LoRA sobre el modelo podado
model = PeftModel.from_pretrained(base_model, adapter_dir)

# Probar la inferencia
prompt = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n¿Qué es la inteligencia artificial?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.7)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
