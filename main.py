import asyncio
import logging
import os
from typing import List
from dotenv import load_dotenv

from grafo import graph
from modelos import DetractorReason

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

def run_pipeline(summaries: List[str], batch_size: int = 20) -> List[DetractorReason]:
    """
    Executa o pipeline Map-Reduce e retorna o Top 10 de razões de detratores.

    Args:
        summaries:   Lista de resumos de ligações de detratores
        batch_size:  Quantos resumos por batch no estágio Map (padrão: 20)

    Returns:
        Lista de DetractorReason ordenada por frequência (Top 10)
    """
    logger.info(f"Iniciando pipeline com {len(summaries)} resumos | batch_size={batch_size}")

    initial_state = {
        "summaries": summaries,
        "batch_size": batch_size,
        "all_raw_reasons": [],
        "top_reasons": [],
    }

    result = graph.invoke(initial_state)

    logger.info("Pipeline finalizado com sucesso")
    return result["top_reasons"]


def print_results(top_reasons: List[DetractorReason]) -> None:
    """Exibe os resultados formatados no terminal."""
    print("\n" + "═" * 50)
    print("  📊  TOP 10 DETRACTOR REASONS")
    print("═" * 50)
    for i, item in enumerate(top_reasons, 1):
        bar = "█" * min(item.count, 40)
        print(f"  {i:2}. {item.reason:<35} {bar} ({item.count})")
    print("═" * 50 + "\n")


SAMPLE_SUMMARIES = [
    "Cliente ligou reclamando que esperou mais de 40 minutos na fila antes de ser atendido.",
    "Atendente não conseguiu resolver o problema e o cliente teve que ligar novamente no dia seguinte.",
    "Cliente insatisfeito pois o boleto veio com valor errado e ninguém conseguiu corrigir.",
    "Ligação caiu duas vezes durante o atendimento e o cliente teve que repetir tudo.",
    "Cliente relata que o atendente foi grosseiro e pouco empático durante a conversa.",
    "Problema com entrega: produto prometido para sexta chegou só na terça seguinte.",
    "Cliente aguardou 50 minutos na espera e ao ser atendido o sistema travou.",
    "Cobrança indevida no cartão do cliente, que precisou acionar o banco por conta própria.",
    "Atendente não tinha conhecimento do produto e deu informações contraditórias.",
    "Cliente pediu cancelamento mas foi transferido três vezes sem conseguir cancelar.",
    "Tom agressivo do atendente deixou o cliente constrangido.",
    "Entrega fora do prazo sem nenhuma comunicação prévia ao cliente.",
    "Sistema fora do ar durante 20 minutos no meio do atendimento.",
    "Cliente recebeu produto errado e o processo de troca foi burocrático demais.",
    "Atendente prometeu retorno em 24h e não retornou.",
    "Cobrança duplicada no cartão de crédito sem explicação.",
    "Fila de espera excessiva mesmo com agendamento prévio.",
    "Atendente leu um script sem personalizar para o problema do cliente.",
    "Cliente teve que explicar o problema cinco vezes para atendentes diferentes.",
    "Produto chegou danificado e a troca levou mais de 15 dias.",
    "Cliente conseguiu resolver apenas parcialmente o que precisava.",
    "Resposta do suporte por e-mail demorou 5 dias.",
    "Cobrança de serviço que o cliente afirma não ter contratado.",
    "Atendente cortou a fala do cliente várias vezes.",
    "Aplicativo com erro persistente e suporte não soube orientar.",
]


if __name__ == "__main__":
    # Verificação de variáveis de ambiente
    required_vars = [
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT",
    ]
    missing = [v for v in required_vars if not os.getenv(v)]
    if missing:
        print(f"❌ Variáveis de ambiente ausentes: {', '.join(missing)}")
        print("   Configure no seu .env antes de executar.")
        exit(1)

    top_reasons = run_pipeline(SAMPLE_SUMMARIES, batch_size=10)
    print_results(top_reasons)
