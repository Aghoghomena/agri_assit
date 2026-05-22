from typing import TypedDict, List, Optional
from langchain_core.documents import Document

class AgriAssistState(TypedDict):
    # Input
    question:              str
    question_type:         Optional[str]

    # Location context (extracted from question)
    location_state:        Optional[str]
    zone:                  Optional[str]
    season:                Optional[str]
    enriched_query:        Optional[str]

    # Climate
    climate_data:          Optional[dict]
    climate_context:       Optional[str]

    # Query expansion
    expanded_queries:      Optional[List[str]]
    hypothetical_answer:   Optional[str]

    # Retrieval
    ranked_lists:          Optional[List[List[dict]]]
    retrieved_docs:        Optional[List[dict]]
    
    # Reranking
    flashrank_docs:        Optional[List[dict]]
    final_docs:            Optional[List[dict]]
    
    # Enrichment
    enriched_docs:         Optional[List[dict]]
    
    # Generation
    answer:                Optional[str]
    sources:               Optional[List[str]]
    
    # Validation
    is_faithful:           Optional[bool]
    retry_count:           Optional[int]

    #summarise the data
    summarised_docs: Optional[List[dict]]