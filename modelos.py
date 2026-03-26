from pydantic import BaseModel, Field
from typing import List


class DetractorReason(BaseModel):
    """Representa uma razão de detrator consolidada com sua frequência."""
    reason: str = Field(description="Label curto e descritivo da razão (ex: 'Frustração com tempo de espera')")
    count: int = Field(description="Quantas ligações apresentaram essa razão")


class MapOutput(BaseModel):
    """Saída do nó Map: lista de razões brutas extraídas de um batch."""
    raw_reasons: List[str] = Field(description="Lista de razões brutas extraídas do batch")


class ReduceOutput(BaseModel):
    """Saída do nó Reduce: Top 10 razões consolidadas e rankeadas."""
    top_reasons: List[DetractorReason] = Field(description="Top 10 razões de detratores por frequência")
