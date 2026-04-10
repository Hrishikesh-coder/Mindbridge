# data/dummy_kb.py
"""
Dummy in-memory knowledge base.
Each entry simulates a scraped mental-health support document.
Replace / extend with real scraped data from r/mentalhealth, 
iCBT workbooks, or therapy docs.
"""

KNOWLEDGE_BASE = [
    {
        "id":   "kb001",
        "text": (
            "The 5-4-3-2-1 grounding technique helps interrupt anxiety spirals. "
            "Name 5 things you can see, 4 you can touch, 3 you can hear, "
            "2 you can smell, and 1 you can taste. "
            "It anchors you in the present moment."
        ),
        "tags": ["grounding", "anxiety", "technique"],
        "source": "CBT workbook",
    },
    {
        "id":   "kb002",
        "text": (
            "Cognitive restructuring (CBT): when a negative automatic thought arises, "
            "ask yourself — what is the evidence for and against this thought? "
            "Am I catastrophising? What would I tell a friend in this situation?"
        ),
        "tags": ["CBT", "depression", "cognitive", "reframing"],
        "source": "CBT workbook",
    },
    {
        "id":   "kb003",
        "text": (
            "Acceptance and Commitment Therapy (ACT): you do not need to fight or "
            "suppress uncomfortable thoughts. Observe them like clouds passing. "
            "You are the sky, not the weather."
        ),
        "tags": ["ACT", "mindfulness", "acceptance"],
        "source": "ACT manual",
    },
    {
        "id":   "kb004",
        "text": (
            "Sleep hygiene significantly affects mood regulation. "
            "Keep a consistent sleep schedule, avoid screens 1 hour before bed, "
            "keep the room cool and dark, and avoid caffeine after 2pm."
        ),
        "tags": ["sleep", "mood", "hygiene"],
        "source": "sleep therapy guide",
    },
    {
        "id":   "kb005",
        "text": (
            "Behavioural activation (BA): depression often causes withdrawal, "
            "which deepens depression. Schedule small, achievable activities "
            "that give you a sense of accomplishment or pleasure — even if "
            "motivation is absent, action comes first."
        ),
        "tags": ["depression", "behavioural activation", "CBT"],
        "source": "BA therapy manual",
    },
    {
        "id":   "kb006",
        "text": (
            "Box breathing for acute stress: inhale for 4 counts, hold for 4, "
            "exhale for 4, hold for 4. Repeat 4 times. "
            "This activates the parasympathetic nervous system."
        ),
        "tags": ["anxiety", "breathing", "stress", "technique"],
        "source": "somatic therapy guide",
    },
    {
        "id":   "kb007",
        "text": (
            "Loneliness is one of the strongest predictors of depression. "
            "Even small social acts — a text to a friend, saying hello to a neighbour — "
            "can meaningfully shift mood over time."
        ),
        "tags": ["loneliness", "depression", "social"],
        "source": "r/mentalhealth",
    },
    {
        "id":   "kb008",
        "text": (
            "If you are experiencing thoughts of self-harm or suicide, "
            "please reach out to a crisis line immediately. "
            "You deserve support from a trained human being. "
            "These feelings are real, and help is available."
        ),
        "tags": ["crisis", "safety", "self-harm", "suicide"],
        "source": "crisis protocol",
    },
    {
        "id":   "kb009",
        "text": (
            "Journaling about difficult emotions for 15–20 minutes can reduce "
            "their intensity over time. Write without editing — the goal is "
            "expression, not perfection."
        ),
        "tags": ["journaling", "emotion regulation", "technique"],
        "source": "expressive writing research",
    },
    {
        "id":   "kb010",
        "text": (
            "When feeling overwhelmed, try the TIPP skill: "
            "Temperature (cold water on face slows heart rate), "
            "Intense exercise (burns off adrenaline), "
            "Paced breathing (slow exhale), "
            "Paired muscle relaxation (tense and release muscle groups)."
        ),
        "tags": ["DBT", "overwhelm", "regulation", "technique"],
        "source": "DBT skills manual",
    },
]