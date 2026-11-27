import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

MODEL_ID = "unsloth/Llama-3.2-1B-Instruct"
OUTPUT_DIR = "./llama3_2_1b_pruned"

print(f"--> Cargando el modelo base: {MODEL_ID}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
config = AutoConfig.from_pretrained(MODEL_ID)

# Cargar el modelo en precisión float16
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="cpu"
)

# Medir parámetros iniciales
params_initial = sum(p.numel() for p in model.parameters())
print(f"Parámetros iniciales: {params_initial / 1e6:.2f}M")

# Poda estructurada del 20% en las capas MLP
PRUNING_RATIO = 0.20
old_intermediate_size = config.intermediate_size
new_intermediate_size = int(old_intermediate_size * (1 - PRUNING_RATIO))

print(f"--> Aplicando poda estructurada MLP:")
print(f"    Dimensión intermedia previa: {old_intermediate_size}")
print(f"    Dimensión intermedia recortada: {new_intermediate_size}")

# Iterar sobre cada capa del Transformer para podar los tensores MLP
for i, layer in enumerate(model.model.layers):
    mlp = layer.mlp
    
    # Podar gate_proj y up_proj (reducir filas a new_intermediate_size)
    mlp.gate_proj.weight = torch.nn.Parameter(mlp.gate_proj.weight[:new_intermediate_size, :])
    mlp.up_proj.weight = torch.nn.Parameter(mlp.up_proj.weight[:new_intermediate_size, :])
    
    # Podar down_proj (reducir columnas a new_intermediate_size)
    mlp.down_proj.weight = torch.nn.Parameter(mlp.down_proj.weight[:, :new_intermediate_size])

# Actualizar la configuración del modelo
config.intermediate_size = new_intermediate_size
model.config = config

# Medir parámetros finales
params_final = sum(p.numel() for p in model.parameters())
reduction = (1 - (params_final / params_initial)) * 100

print(f"\n================ RESUMEN DE PODA ================")
print(f"Parámetros finales: {params_final / 1e6:.2f}M")
print(f"Reducción total de parámetros: {reduction:.2f}%")
print(f"=================================================\n")

# Guardar el modelo podado y el tokenizador
print(f"--> Guardando el modelo podado en: {OUTPUT_DIR}")
os.makedirs(OUTPUT_DIR, exist_ok=True)
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("¡Poda completada exitosamente!")
