import os
from dotenv import load_dotenv

from stt import transcribe
from language import detect_language, get_language_name
from climate import get_climate_data, format_climate_for_prompt, get_current_season
from knowledge_base.nigeria_context import get_zone_context, format_zone_for_prompt
from retriever import MultiRetriever
from rag import generate_response
from tts import speak_text

load_dotenv()

# ── Load retriever once at startup ────────────────────────────
# We load this once so the model and index are not
# reloaded on every farmer query — that would be slow
print("⏳ Initialising AgriAssist pipeline...")
retriever = MultiRetriever()
print("✅ Pipeline ready")

def run_pipeline(audio_path: str, image_path: str = None, state: str = None, txt_query: str = None, is_audio: bool = False) -> dict:
    """
    Runs the full AgriAssist pipeline.

    Takes farmer inputs and returns a spoken advisory
    response grounded in Nigerian agricultural knowledge.

    Args:
        audio_path:  Path to farmer's voice recording
        image_path:  Path to crop photo (optional)
        state:       Nigerian state farmer is in

    Returns:
        dict with all results for Gradio UI to display
    """
     
    result = {
        "transcription":    "",
        "language_name":    "",
        "language_code":    "en",
        "climate_summary":  "",
        "zone_summary":     "",
        "top_match":        "",
        "retrieved_chunks": [],
        "response_text":    "",
        "audio_path":       None,
        "success":          False,
        "error":            None
    }
     
    try:
        # 1. Transcribe audio to text if its an audio query or use txt_query if provided
        print(f"\n[1/6] Transcribing audio...")

        if is_audio:
            transcription_result = transcribe(audio_path)
            print(f"audio transcription result: {transcription_result}")
            print(f"DEBUG engine used: {transcription_result.get('engine')}")
            print(f"DEBUG original text: {transcription_result.get('original_text')}")
            print(f"DEBUG final text: {transcription_result.get('text')}")
            if not transcription_result["success"] or not transcription_result["text"]:
                result["error"] = "Could not transcribe audio"
                return result
            result["transcription"] = transcription_result["text"]
            transcription = transcription_result["text"]
            print(f"      ✅ {transcription}")
        elif txt_query:
            result["transcription"] = txt_query
            transcription = txt_query
            print(f"      ✅ {transcription}")

        # 2. Detect language
        # Whisper detects language automatically, but we run it through our own function to get a friendly name for the UI
        print(f"\n[2/6] Detecting language... for query: {transcription}")
        lang_result = detect_language(transcription)
        language_code = lang_result["code"]
        language_name = lang_result["name"]
        result["language_code"] = language_code
        result["language_name"] = language_name
        print(f"      ✅ {language_name}")

        # 3. Get climate and zone for farmer's location
        print(f"\n[3/6] Fetching climate and zone data for {state}...")
        zone_ctx = get_zone_context(state)
        zone_string = format_zone_for_prompt(state)

        climate_string = format_climate_for_prompt(state)
        climate_data = get_climate_data(state)

        result["zone_summary"] = (
            f"{zone_ctx['zone']} — "
            f"Rainfall: {zone_ctx['rainfall']} — "
            f"Dry season: {zone_ctx['dry_season_months']} months"
        )

        result["climate_summary"] = (
            f"{climate_data.get('condition', 'unknown').replace('_', ' ').title()} — "
            f"Rainfall: {climate_data.get('total_rainfall_14days_mm', 'N/A')}mm "
            f"(last 14 days)"
        )
        print(f"      ✅ Zone: {zone_ctx['zone']}")
        print(f"      ✅ Climate: {result['climate_summary']}")

        # ── STEP 4 — Retrieve relevant knowledge ──────────────────
        print(f"\n[4/6] Searching knowledge base...")
        chunks = retriever.search(
            query=transcription,
            top_k=3,
            state=state,
            zone=zone_ctx["zone"],
            season=get_current_season(
                zone_ctx["dry_season_months"]
            )
        )
        result["retrieved_chunks"] = chunks
        if chunks:
            result["top_match"] = (
                f"{chunks[0]['source']} "
                f"(relevance: {chunks[0]['score']})"
            )
            print(f"      ✅ Top match: {result['top_match']}")
        else:
            result["top_match"] = "No strong match found"
            print(f"      ⚠️  No strong match found")

  # ── STEP 5 — Generate RAG response ────────────────────────
        print(f"\n[5/6] Generating response in {language_name}...")
        rag_result = generate_response(
            farmer_query=transcription,
            retrieved_chunks=chunks,
            zone_context=zone_string,
            climate_context=climate_string,
            language_code=language_code
        )
        if not rag_result["success"]:
            print(f"      ⚠️  RAG generation failed — {rag_result['error']}")
            result["error"] = rag_result["error"]
            return result
        
        response_text = rag_result["response"]
        result["response_text"] = response_text
        print(f"      ✅ Response generated ({rag_result['tokens_used']} tokens)")

         # ── STEP 6 — Convert to speech if it is an audio query ────────────────────────────
        if is_audio:
            print(f"\n[6/6] Converting to speech...")

            audio_path_out = speak_text(response_text, language_code)

            if audio_path_out:
                result["audio_path"] = audio_path_out
                print(f"      ✅ Audio saved: {audio_path_out}")
            else:
                print(f"      ⚠️  Audio generation failed — text response available")

        result["success"] = True
        print(f"\n✅ Pipeline complete")
        return result

    except Exception as e:
        result["error"] = str(e)
        print(f"\n❌ Pipeline error: {e}")
        return result



text_query_test_cases = [
        # Pidgin queries
        {
            "query": "my cassava leaf don yellow and e get brown spot, wetin i go do?",
            "state": "Lagos",
            "description": "Pidgin — disease symptom"
        },
    ]

audio_query_test_cases = [
        # Pidgin queries
        {
            "audio_path": "audio_tests/audio1.m4a",
            "state": "Ogun",
            "description": "Pidgin — disease symptom",
            "expected_query": "My cassava leaf don yellow and e get brown spot for the middle"
        },
        # {
        #     "audio_path": "audio_tests/audio2.m4a",
        #     "state": "Benue",
        #     "description": "English — planting advice",
        #     "expected_query": "When should I plant cassava and how do I treat mosaic disease"
        # },
    ]



# ── Test ──────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    print("\n🌱 Testing AgriAssist Pipeline")
    print("=" * 50)

     # ── Select mode ───────────────────────────────────────────
    print("\nSelect mode:")
    print("  1. text  — we will run through predefined text queries (for testing)")
    print("  2. audio — we will run through audio queries (requires microphone input)")
    mode = input("\nEnter mode (text/audio): ").strip().lower()
    if mode not in ("text", "audio"):
        print("❌ Invalid mode. Please enter 'text' or 'audio'.")
        exit(1)

    # ── Text mode ─────────────────────────────────────────────
    if mode == "text":
        results_summary = []

        for i, case in enumerate(text_query_test_cases, 1):
            print(f"\n\n📍 TEST {i}/{len(text_query_test_cases)}")
            print(f"   Description: {case['description']}")
            print(f"   State:       {case['state']}")
            print(f"   Query:       {case['query']}")
            print("─" * 55)

            result = run_pipeline(
                audio_path=None,
                state=case["state"],
                txt_query=case["query"],
                is_audio=False
            )

            # Store summary for final report
            results_summary.append({
                "test": i,
                "description": case["description"],
                "state": case["state"],
                "query": case["query"],
                "language": result.get("language_name", "unknown"),
                "top_match": result.get("top_match", "none"),
                "success": result.get("success", False),
                "response": result.get("response_text", ""),
            })

            print("\n⏸  Press Enter for next query or Ctrl+C to stop...")
            input()
            # ── Final summary ─────────────────────────────────────────
            print("\n\n" + "=" * 55)
            print("📊 TEST SUMMARY")
            print("=" * 55)

            passed = sum(1 for r in results_summary if r["success"])
            print(f"\nTotal:   {len(results_summary)}")
            print(f"Passed:  {passed}")
            print(f"Failed:  {len(results_summary) - passed}")

            print("\n{:<6} {:<25} {:<12} {:<10}".format(
                "Test", "Description", "Language", "Status"
            ))
            print("─" * 55)

            for r in results_summary:
                status = "✅" if r["success"] else "❌"
                print("{:<6} {:<25} {:<12} {:<10}".format(
                    r["test"],
                    r["description"][:24],
                    r["language"][:11],
                    status
                ))
                if r["response"]:
                    print(f"       Response: {r['response']}\n")

            print("=" * 55)

        # ── Audio mode ───────────────────────────────────────────
    elif mode == "audio":
        results_summary = []

        for i, case in enumerate(audio_query_test_cases, 1):
            print(f"\n\n📍 TEST {i}/{len(audio_query_test_cases)}")
            print(f"   Description: {case['description']}")
            print(f"   State:       {case['state']}")
            print(f"   Audio Path:  {case['audio_path']}")
            print("─" * 55)

            result = run_pipeline(
                audio_path=case["audio_path"],
                state=case["state"],
                txt_query=None,
                is_audio=True
            )

            print(f"\nTranscription: {result.get('transcription', '')}")
            print(f"Language:      {result.get('language_name', '')}")
            print(f"Top Match:     {result.get('top_match', '')}")
            print(f"Response Text: {result.get('response_text', '')[:200]}...")
            if result.get("audio_path"):
                print(f"Audio Response saved at: {result['audio_path']}")

            results_summary.append({
                "test": i,
                "description": case["description"],
                "state": case["state"],
                "transcription": result.get("transcription", ""),
                "language": result.get("language_name", "unknown"),
                "top_match": result.get("top_match", "none"),
                "response": result.get("response_text", ""),
                "audio_path": result.get("audio_path"),
                "success": result.get("success", False),
            })

            print("\n⏸  Press Enter for next query or Ctrl+C to stop...")
            input()

        # ── Final summary ─────────────────────────────────────────
        print("\n\n" + "=" * 55)
        print("📊 AUDIO TEST SUMMARY")
        print("=" * 55)

        passed = sum(1 for r in results_summary if r["success"])
        print(f"\nTotal:   {len(results_summary)}")
        print(f"Passed:  {passed}")
        print(f"Failed:  {len(results_summary) - passed}")

        print("\n{:<6} {:<25} {:<12} {:<10}".format(
            "Test", "Description", "Language", "Status"
        ))
        print("─" * 55)

        for r in results_summary:
            status = "✅" if r["success"] else "❌"
            print("{:<6} {:<25} {:<12} {:<10}".format(
                r["test"],
                r["description"][:24],
                r["language"][:11],
                status
            ))
            print(f"       Transcription: {r['transcription']}")
            if r["response"]:
                print(f"       Response:      {r['response'][:200]}...")
            if r["audio_path"]:
                print(f"       Audio saved:   {r['audio_path']}")
            print()

        print("=" * 55)

