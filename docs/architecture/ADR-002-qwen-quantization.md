# ADR-002: Qwen 2.5-0.5B com Quantização INT4

**Status**: Aceita
**Data**: 2026-04-24
**Decisores**: Grupo XX

## Contexto

A Etapa 2 do Datathon exige LLM serving via API. O modelo deve ser servido
com quantização e benchmarks documentados.

## Decisão

Adotar **Qwen 2.5-0.5B-Instruct** com quantização **INT4 (NF4)** via `bitsandbytes`.

### Justificativa

1. **Tamanho compacto**: 0.5B parâmetros — cabe em GPU consumer com LSTM co-localizado.
2. **Qualidade**: Qwen 2.5 líder entre modelos sub-1B em benchmarks multilíngues.
3. **Quantização NF4**: Reduz VRAM de ~1GB (FP16) para ~300MB (INT4).
4. **Compatibilidade**: Funciona com `transformers` + `bitsandbytes` sem servidor separado.

### Configuração

```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
```

## Alternativas Consideradas

| Alternativa | Razão de descarte |
|---|---|
| vLLM | Overhead de infra para modelo de 0.5B |
| GGUF/llama.cpp | Não utiliza PyTorch (rubrica) |
| Qwen 1.5B | VRAM insuficiente para co-localização com LSTM |
| GPT-4o via API | Custo e dependência de rede |

## Consequências

- (+) Baixo consumo de VRAM, co-localiza com LSTM
- (+) Sem dependência de API externa
- (-) Qualidade limitada vs modelos maiores
- (-) `bitsandbytes` requer Linux ou WSL2 para CUDA
