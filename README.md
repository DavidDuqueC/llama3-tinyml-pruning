# Compresión y Despliegue On-Device de Llama-3.2-1B (TinyML)

Pipeline para comprimir **Llama-3.2-1B-Instruct** mediante poda estructurada, fine-tuning
con LoRA en dos fases y cuantización, y desplegarlo localmente en un dispositivo Android
(teléfono o tablet) con [llama.cpp](https://github.com/ggerganov/llama.cpp) sobre Termux.

Todo el entrenamiento se ejecuta en **CPU** (no requiere GPU dedicada).

## Resultado

| Etapa | Artefacto | Tamaño |
|---|---|---|
| Modelo base (FP16) | — | ~2,1 GB |
| GGUF cuantizado (Q8_0) | `llama3_2_1b_v2_q8_0.gguf` | 1,26 GiB |

Reducción por poda MLP: `intermediate_size` 8192 → 6553 (−20%).
Reducción por cuantización FP16 → Q8_0: ≈38%.

## Requisitos

- Python 3.10+ (probado en 3.12)
- CPU (no se necesita GPU)
- ~10 GB de disco libre para los modelos intermedios

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> Nota: los modelos `.gguf` y las carpetas de pesos NO se incluyen en el repositorio
> (están en `.gitignore` por su tamaño). Se regeneran ejecutando el pipeline.

## Pipeline paso a paso

```bash
# Fase 0: preparar el dataset (Alpaca, 3.000 muestras, plantilla Llama-3)
python prepare_dataset.py

# Paso 1: poda estructurada del 20% en las capas MLP
python prune_llama.py

# Paso 2: fine-tuning de recuperación (LoRA Fase 1, dataset Alpaca)
python finetune_llama.py
#   -> fusionar manualmente los adaptadores -> ./llama3_2_1b_merged

# Paso 3: fine-tuning continuo (LoRA Fase 2, dataset OpenPlatypus, STEM/lógica)
python finetune_publico.py

# Paso 4: fusión final de los adaptadores Fase 2
python merge_lora.py

# (opcional) probar inferencia con transformers
python test_inference.py
```

## Conversión a GGUF y cuantización (llama.cpp)

```bash
# clonar y compilar llama.cpp (no se incluye en este repo)
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp && cmake -B build && cmake --build build --config Release -j && cd ..

# convertir a GGUF FP16
python llama.cpp/convert_hf_to_gguf.py ./llama3_2_1b_v2_merged --outfile ./llama3_2_1b_v2_fp16.gguf

# cuantizar a Q8_0
./llama.cpp/build/bin/llama-quantize ./llama3_2_1b_v2_fp16.gguf ./llama3_2_1b_v2_q8_0.gguf q8_0
```

## Despliegue on-device (Termux en Android)

En el dispositivo Android (ARM64), dentro de Termux:

```bash
pkg update && pkg upgrade -y
pkg install -y git cmake clang
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp && cmake -B build && cmake --build build --config Release -j$(nproc)
```

Transferir el `.gguf` al dispositivo (por ejemplo con `scp -P 8022`) y ejecutar:

```bash
./build/bin/llama-cli \
  -m llama3_2_1b_v2_q8_0.gguf \
  --temp 0.2 \
  --repeat-penalty 1.25 \
  -n 256
```

El modelo corre 100% local, sin conexión a internet.

## Scripts

| Archivo | Función |
|---|---|
| `prepare_dataset.py` | Descarga y formatea el dataset Alpaca (3.000 muestras) |
| `prune_llama.py` | Poda estructurada del 20% en las capas MLP |
| `finetune_llama.py` | Fine-tuning de recuperación con LoRA (Fase 1) |
| `merge_lora.py` | Fusión de los adaptadores LoRA |
| `finetune_publico.py` | Fine-tuning continuo con LoRA (Fase 2, OpenPlatypus) |
| `test_inference.py` | Prueba de inferencia con transformers |

## Licencia

El modelo base Llama-3.2 está sujeto a la licencia de Meta. Revisa sus términos
antes de redistribuir pesos derivados.
