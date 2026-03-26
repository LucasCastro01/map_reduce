import json
import logging
from typing import List

from langchain_openai import AzureChatOpenAI
from langgraph.types import Send

from state import BatchState, OverallState
from modelos import MapOutput, ReduceOutput

logger = logging.getLogger(__name__)

def get_llm() -> AzureChatOpenAI:
    """Retorna instância do Azure OpenAI. Lê variáveis de ambiente automaticamente."""
    return AzureChatOpenAI(
        azure_deployment="gpt-4o",    
        api_version="2024-02-01",
        temperature=0,
    )

def split_into_batches(state: OverallState) -> List[Send]:
    """
    Divide os resumos em batches e emite um Send por batch.
    Cada Send dispara o nó 'map_batch' com seu próprio BatchState.
    """
    summaries = state["summaries"]
    batch_size = state.get("batch_size", 20)

    batches = [
        summaries[i : i + batch_size]
        for i in range(0, len(summaries), batch_size)
    ]

    logger.info(f"Dividindo {len(summaries)} resumos em {len(batches)} batches de até {batch_size}")

    return [Send("map_batch", {"batch": batch, "raw_reasons": []}) for batch in batches]

MAP_PROMPT = """Você é um analista de qualidade especializado em atendimento ao cliente.

Analise os resumos abaixo de ligações de detratores (clientes insatisfeitos).
Para cada resumo, extraia UMA razão curta e direta (máximo 5 palavras) que explica
a principal causa da insatisfação do cliente.

REGRAS:
- Seja objetivo e consistente no formato (ex: "Demora no atendimento", "Problema não resolvido")
- Não repita razões idênticas — se dois resumos têm a mesma razão, inclua apenas uma vez por ocorrência
- Retorne APENAS um JSON válido, sem texto extra, sem markdown

Formato esperado:
{{"raw_reasons": ["razão 1", "razão 2", ...]}}

Resumos:
{summaries_text}
"""

def map_batch(state: BatchState) -> dict:
    """Processa um batch de resumos e retorna lista de razões brutas."""
    llm = get_llm()
    batch = state["batch"]

    summaries_text = "\n".join(f"{i+1}. {s}" for i, s in enumerate(batch))
    prompt = MAP_PROMPT.format(summaries_text=summaries_text)

    logger.info(f"Map: processando batch com {len(batch)} resumos")

    response = llm.invoke(prompt)
    content = response.content.strip()

    # Remove blocos de markdown se o modelo incluir
    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()

    parsed = MapOutput.model_validate_json(content)
    logger.info(f"Map: extraídas {len(parsed.raw_reasons)} razões brutas")

    return {"all_raw_reasons": parsed.raw_reasons}


# ─────────────────────────────────────────────
#  NÓ: Reduce — consolida e ranqueia Top 10
# ─────────────────────────────────────────────

REDUCE_PROMPT = """Você é um analista de qualidade especializado em atendimento ao cliente.

Você recebeu {total} razões brutas extraídas de ligações de detratores.
Algumas razões são semanticamente similares e devem ser agrupadas.

SUA TAREFA:
1. Agrupe razões semanticamente similares em uma categoria única com label claro
2. Some as ocorrências de cada grupo
3. Ordene do mais frequente para o menos frequente
4. Retorne as Top 10 categorias

EXEMPLOS de agrupamento semântico:
- "Demora no atendimento" + "Espera muito longa" + "Atendimento demorado" → "Demora no atendimento" (count: 3)
- "Atendente grosseiro" + "Falta de educação" → "Falta de cordialidade" (count: 2)

Retorne APENAS um JSON válido, sem texto extra, sem markdown:
{{"top_reasons": [{{"reason": "Label da razão", "count": N}}, ...]}}

Razões brutas:
{raw_reasons_text}
"""

def reduce_reasons(state: OverallState) -> dict:
    """Consolida todas as razões brutas e retorna o Top 10."""
    llm = get_llm()
    all_reasons = state["all_raw_reasons"]
    raw_reasons_text = "\n".join(f"- {r}" for r in all_reasons)

    prompt = REDUCE_PROMPT.format(
        total=len(all_reasons),
        raw_reasons_text=raw_reasons_text,
    )

    logger.info(f"Reduce: consolidando {len(all_reasons)} razões brutas → Top 10")

    response = llm.invoke(prompt)
    content = response.content.strip()

    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()

    parsed = ReduceOutput.model_validate_json(content)

    # Garante máximo de 10 e ordena por count desc
    top10 = sorted(parsed.top_reasons, key=lambda x: x.count, reverse=True)[:10]

    logger.info(f"Reduce: Top 10 gerado com sucesso")
    return {"top_reasons": top10}
