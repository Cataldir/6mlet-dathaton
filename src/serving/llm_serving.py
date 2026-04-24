"""llm_serving.py

Serving do LLM Qwen 2.5-0.5B-Instruct com quantização INT4 (bitsandbytes).
Segue o padrão de quantização do repositório de referência productization.

A quantização NF4 reduz o consumo de VRAM de ~1GB (FP16) para ~300MB,
permitindo co-localizar LSTM + LLM numa única GPU consumer-grade.
"""
import logging
from functools import lru_cache

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def load_quantized_model(
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    quantize: bool = True,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Carrega modelo Qwen com quantização INT4 via bitsandbytes.

    Args:
        model_name: Nome do modelo no HuggingFace Hub.
        quantize: Se True, aplica quantização NF4.

    Returns:
        Tupla (model, tokenizer).
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    if quantize:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        logger.info("Modelo %s carregado com quantização INT4 (NF4)", model_name)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        logger.info("Modelo %s carregado em FP16", model_name)

    model.eval()
    return model, tokenizer


def generate_response(
    prompt: str,
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    max_new_tokens: int = 512,
    temperature: float = 0.1,
    quantize: bool = True,
) -> str:
    """Gera resposta do LLM para um prompt.

    Args:
        prompt: Texto de entrada.
        model_name: Nome do modelo.
        max_new_tokens: Máximo de tokens gerados.
        temperature: Temperatura de sampling.
        quantize: Se True, usa modelo quantizado.

    Returns:
        Texto gerado pelo modelo.
    """
    model, tokenizer = load_quantized_model(model_name, quantize)

    messages = [
        {"role": "system", "content": "Você é um analista financeiro especializado."},
        {"role": "user", "content": prompt},
    ]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=max(temperature, 0.01),
            do_sample=temperature > 0,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True)
