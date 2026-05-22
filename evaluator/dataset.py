from langsmith import Client

# Full set of 30 questions — kept for future use.
ALL_QUESTIONS = [
    # ── Disease diagnosis ──────────────────────────────────────
    {
        "question": "My cassava leaves have yellow mosaic patches and the plant looks stunted. What disease is this and how do I treat it?",
        "state": "Ogun", "zone": "Rainforest",
    },
    {
        "question": "The tips of my cassava stems are dying back and the leaves are wilting. What is causing this?",
        "state": "Benue", "zone": "Guinea Savanna",
    },
    {
        "question": "I found brown marks inside the root when I cut my cassava open. The leaves are also yellowing. What is happening?",
        "state": "Rivers", "zone": "Rainforest",
    },
    {
        "question": "What are the symptoms of cassava brown streak disease and how is it different from cassava mosaic disease?",
        "state": "Lagos", "zone": "Rainforest",
    },
    {
        "question": "My cassava stems have water-soaked lesions that are turning brown and spreading. What disease is this and how do I control it?",
        "state": "Kogi", "zone": "Guinea Savanna",
    },
    {
        "question": "The leaves on my cassava are curling inward and turning pale green. What could be causing this?",
        "state": "Imo", "zone": "Rainforest",
    },
    {
        "question": "My cassava farm had mosaic disease last season. How do I prevent it from coming back this planting season?",
        "state": "Osun", "zone": "Derived Savanna",
    },
    {
        "question": "Some of my cassava plants have angular brown spots on the leaves with a yellow halo around them. What disease is this?",
        "state": "Cross River", "zone": "Rainforest",
    },

    # ── Pest management ────────────────────────────────────────
    {
        "question": "I am seeing very small white insects under my cassava leaves and the leaves are turning yellow. How do I get rid of them?",
        "state": "Oyo", "zone": "Derived Savanna",
    },
    {
        "question": "Something is eating the roots of my cassava underground. When I harvest the tubers they have holes and scars. What pest is responsible?",
        "state": "Enugu", "zone": "Derived Savanna",
    },
    {
        "question": "My cassava stems are covered with a powdery white substance and the plants look weak. Is this a pest or a disease and how do I treat it?",
        "state": "Anambra", "zone": "Derived Savanna",
    },
    {
        "question": "There are insects chewing holes in my cassava leaves at night. How do I identify and control them?",
        "state": "Delta", "zone": "Rainforest",
    },
    {
        "question": "How do I control whiteflies on my cassava farm without using expensive chemicals?",
        "state": "Katsina", "zone": "Sudan Savanna",
    },

    # ── Farming advice ─────────────────────────────────────────
    {
        "question": "When is the best time to plant cassava in Kano State and how deep should I plant the stem cuttings?",
        "state": "Kano", "zone": "Sudan Savanna",
    },
    {
        "question": "How far apart should I space my cassava plants and how many stems can I plant per hectare?",
        "state": "Kaduna", "zone": "Guinea Savanna",
    },
    {
        "question": "Which fertilizer is best for cassava farming and when should I apply it for the best results?",
        "state": "Edo", "zone": "Rainforest",
    },
    {
        "question": "My soil is very acidic. How can I improve it before planting cassava?",
        "state": "Ekiti", "zone": "Derived Savanna",
    },
    {
        "question": "My cassava farm is on a slope and I am losing topsoil during heavy rain. How can I control erosion?",
        "state": "Plateau", "zone": "Guinea Savanna",
    },
    {
        "question": "How do I know when my cassava is ready to harvest? My stems are already 12 months old.",
        "state": "Niger", "zone": "Guinea Savanna",
    },
    {
        "question": "My cassava plants are growing slowly and the leaves are pale. Could this be a nutrient deficiency and how do I fix it?",
        "state": "Nasarawa", "zone": "Guinea Savanna",
    },

    # ── Variety selection ──────────────────────────────────────
    {
        "question": "Which cassava variety is most resistant to cassava mosaic disease and gives a high yield in southwest Nigeria?",
        "state": "Ogun", "zone": "Rainforest",
    },
    {
        "question": "I need a cassava variety that matures within 8 months. Which one is recommended for Borno State?",
        "state": "Borno", "zone": "Sudan Savanna",
    },
    {
        "question": "Which IITA-recommended cassava variety is best suited for a small farmer with limited inputs in Taraba State?",
        "state": "Taraba", "zone": "Guinea Savanna",
    },
    {
        "question": "Which cassava variety gives the highest starch content and is good for making garri in southeast Nigeria?",
        "state": "Abia", "zone": "Rainforest",
    },

    # ── Post harvest ───────────────────────────────────────────
    {
        "question": "How do I store fresh cassava roots for more than one week without them rotting?",
        "state": "Kwara", "zone": "Guinea Savanna",
    },
    {
        "question": "My garri is coming out with a sour taste and dark colour. What am I doing wrong during processing?",
        "state": "Ondo", "zone": "Rainforest",
    },
    {
        "question": "How do I process cassava into flour that can be stored for up to 6 months? What is the best drying method?",
        "state": "Oyo", "zone": "Derived Savanna",
    },

    # ── General ────────────────────────────────────────────────
    {
        "question": "What are the main reasons for low cassava yield in Nigeria and what can I do to improve my harvest?",
        "state": "Nasarawa", "zone": "Guinea Savanna",
    },
    {
        "question": "My cassava farm is near a river and floods every rainy season. Can I still grow cassava there and what steps should I take?",
        "state": "Kebbi", "zone": "Sudan Savanna",
    },
    {
        "question": "My cassava plants suddenly wilted and died after heavy rain. The roots are soft and smell bad. What happened and can I save the remaining plants?",
        "state": "Lagos", "zone": "Rainforest",
    },
]

# 20-question test subset — broad coverage across all categories.
# Swap QUESTIONS for ALL_QUESTIONS when ready for the full 30-question run.
QUESTIONS = [
    # Disease diagnosis (6)
    ALL_QUESTIONS[0],   # mosaic patches — stunted plant
    ALL_QUESTIONS[1],   # stem tip dieback — wilting
    ALL_QUESTIONS[3],   # brown streak vs mosaic difference
    ALL_QUESTIONS[4],   # water-soaked lesions on stems
    ALL_QUESTIONS[6],   # preventing mosaic recurrence
    ALL_QUESTIONS[7],   # angular brown spots with yellow halo
    # Pest management (4)
    ALL_QUESTIONS[8],   # white insects under leaves
    ALL_QUESTIONS[9],   # underground root damage
    ALL_QUESTIONS[10],  # powdery white substance on stems
    ALL_QUESTIONS[12],  # whitefly control without chemicals
    # Farming advice (4)
    ALL_QUESTIONS[13],  # planting time — Kano State
    ALL_QUESTIONS[15],  # fertilizer type and timing
    ALL_QUESTIONS[17],  # erosion on slopes
    ALL_QUESTIONS[18],  # knowing when to harvest
    # Variety selection (3)
    ALL_QUESTIONS[20],  # mosaic-resistant high-yield variety
    ALL_QUESTIONS[21],  # early-maturing variety — Borno
    ALL_QUESTIONS[23],  # high starch for garri — southeast
    # Post harvest (2)
    ALL_QUESTIONS[24],  # storing fresh roots
    ALL_QUESTIONS[25],  # sour dark garri — processing error
    # General (1)
    ALL_QUESTIONS[27],  # low yield causes
]


def create_langsmith_dataset(dataset_name: str = "agriassist-cassava-eval") -> str:
    # Uploads the 30 questions to LangSmith as a dataset with inputs only.
    # No reference outputs — the pipeline output is what gets evaluated.
    client = Client()

    dataset = client.create_dataset(
        dataset_name=dataset_name,
        description=(
            "30 cassava farming questions from Nigerian farmers across all "
            "agroecological zones and languages. No reference answers — "
            "used for LLM-as-judge evaluation of answer relevance and accuracy."
        ),
    )

    examples = [
        {
            "inputs": {
                "question": q["question"],
                "state":    q["state"],
                "zone":     q["zone"],
            }
            # no outputs — we evaluate without ground truth
        }
        for q in QUESTIONS
    ]

    client.create_examples(dataset_id=dataset.id, examples=examples)

    print(f"✅ Dataset '{dataset_name}' created with {len(examples)} examples")
    print(f"   View at: https://smith.langchain.com/datasets/{dataset.id}")
    return dataset_name


if __name__ == "__main__":
    create_langsmith_dataset()
