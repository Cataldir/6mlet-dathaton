"""react_agent.py

Agente ReAct com tools customizadas para o domínio financeiro.
Usa Qwen quantizado via LLM serving local.

Referência: Yao et al. (2023) — ReAct: Synergizing Reasoning and Acting
            in Language Models. https://arxiv.org/abs/2210.03629

Design Pattern: Strategy — o agente é configurável com diferentes
conjuntos de tools e modelos LLM.
"""
import logging

from langchain.agents import AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from langchain.tools import Tool
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline

from src.serving.llm_serving import load_quantized_model

logger = logging.getLogger(__name__)

REACT_PROMPT = PromptTemplate.from_template(
    """Você é um analista financeiro especializado em previsão de preços de ações.
Use as ferramentas disponíveis para responder perguntas sobre ações,
previsões e análises técnicas.

Ferramentas disponíveis:
{tools}

Use o formato:
Thought: pensar sobre o que fazer
Action: nome_da_ferramenta
Action Input: input para a ferramenta
Observation: resultado da ferramenta
... (repita Thought/Action/Observation quantas vezes necessário)
Thought: Agora sei a resposta final
Final Answer: resposta para o usuário

Pergunta: {input}
{agent_scratchpad}"""
)


def _build_llm_pipeline(
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    quantize: bool = True,
) -> HuggingFacePipeline:
    """Constrói pipeline HuggingFace para uso com LangChain."""
    model, tokenizer = load_quantized_model(model_name, quantize)
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        temperature=0.1,
        do_sample=True,
        return_full_text=False,
    )
    return HuggingFacePipeline(pipeline=pipe)


def create_datathon_agent(
    tools: list[Tool],
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    quantize: bool = True,
) -> AgentExecutor:
    """Cria agente ReAct para o Datathon.

    Args:
        tools: Lista de ferramentas (≥ 3 obrigatório pelo Datathon).
        model_name: Modelo LLM a utilizar.
        quantize: Se True, usa quantização INT4.

    Returns:
        AgentExecutor configurado.
    """
    if len(tools) < 3:
        logger.warning("Datathon exige ≥ 3 tools. Fornecidas: %d", len(tools))

    llm = _build_llm_pipeline(model_name, quantize)
    agent = create_react_agent(llm=llm, tools=tools, prompt=REACT_PROMPT)

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=10,
        handle_parsing_errors=True,
    )
