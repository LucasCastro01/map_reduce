from typing import List, Annotated
from typing_extensions import TypedDict
from langgraph.graph import add_messages
import operator

from modelos import DetractorReason


class BatchState(TypedDict):
    """Estado de um nó Map individual — processa um único batch de resumos."""
    batch: List[str]         
    raw_reasons: List[str]     


class OverallState(TypedDict):
    """Estado global do grafo."""
    summaries: List[str]         
    batch_size: int                                         
    all_raw_reasons: Annotated[List[str], operator.add]       
    top_reasons: List[DetractorReason]                        
