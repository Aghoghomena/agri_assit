import os
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from config import llm
from language import get_response_language_instruction


def generate_response(farmer_query: str,retrieved_chunks: list,zone_context: str,climate_context: str,language_code: str = "en") -> dict:
    """
    Generates a grounded advisory response using Claude.

    Takes everything the pipeline has collected:
    - Farmer's question
    - Retrieved knowledge chunks from FAISS
    - Nigerian zone context
    - Real-time climate context
    - Detected language

    Returns a response grounded only in retrieved
    knowledge — Claude cannot hallucinate treatments
    or diseases that are not in the retrieved chunks.

    Args:
        farmer_query:     Transcribed farmer question
        retrieved_chunks: Top-k chunks from retriever.py
        zone_context:     Formatted string from nigeria_context.py
        climate_context:  Formatted string from climate.py
        language_code:    Detected language code

    Returns:
        dict with response_text and metadata
    """
    # ── Build retrieved knowledge string ──────────────────────
    if retrieved_chunks:
        knowledge = "RETRIEVED KNOWLEDGE:\n"
        knowledge += "─" * 40 + "\n"
        for i, chunk in enumerate(retrieved_chunks, 1):
            knowledge += f"\n[{i}] Source: {chunk['source']}\n"
            knowledge += f"    Score: {chunk['score']}\n"
            knowledge += f"    Content: {chunk['text']}\n"
    else:
        knowledge = "No specific knowledge retrieved."

    # ── Get language instruction ──────────────────────────────
    language_instruction = get_response_language_instruction(
        language_code
    )

      # ── Build system prompt ───────────────────────────────────
    system_prompt = f"""You are AgriAssist, a friendly and knowledgeable crop disease advisor for Nigerian smallholder cassava farmers.

    Your task is to provide accurate and helpful advice based on the following information:

    STRICT RULES:
    1. ONLY use information from the RETRIEVED KNOWLEDGE below
    2. NEVER invent diseases, treatments or facts not in the context
    3. If you cannot find relevant information say so honestly
    4. Keep response under 150 words
    5. Be warm and practical — talk like a helpful friend not a textbook
    6. Always end with one actionable next step

    LANGUAGE RULE:
    {language_instruction}

    RESPONSE STRUCTURE:
    - What the problem likely is
    - Why it is happening (connect to weather/zone if relevant)
    - What to do about it (practical steps)
    - One specific next step to take today"""

    user_message = F"""{zone_context}
   {climate_context}
   {knowledge}

    FARMER QUERY:"{farmer_query}"

    Generate a warm, grounded advisory response following all rules above.
    """

    # ── Call LLM ───────────────────────────────────────────
    try:
        message = llm.messages.create(
            max_tokens=400,
            messages=[
                {
                    "role": "user",
                    "content": user_message
                }
            ],
            system=system_prompt
        )

        response_text = message.content[0].text.strip()

        return {
            "response": response_text,
            "language": language_code,
            "tokens_used": message.usage.input_tokens +
                           message.usage.output_tokens,
            "success": True,
            "error": None
        }

    except Exception as e:
        return {
            "response": (
                "Sorry, I could not generate a response. "
                "Please check your API key and try again."
            ),
            "language": language_code,
            "tokens_used": 0,
            "success": False,
            "error": str(e)
        }
