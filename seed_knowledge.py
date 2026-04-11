import sys
sys.path.insert(0, ".")

from memory.semantic_store import store_texts, collection_info

KNOWLEDGE = [
    "Deep diaphragmatic breathing activates the parasympathetic nervous system and reduces acute anxiety.",
    "The 4-7-8 breathing technique: inhale for 4 seconds, hold for 7, exhale for 8. Calms the nervous system rapidly.",
    "Cognitive restructuring helps identify and challenge anxious thoughts by examining evidence for and against them.",
    "Grounding techniques like 5-4-3-2-1 redirect focus to the present moment and interrupt anxiety spirals.",
    "Progressive muscle relaxation — tensing and releasing muscle groups — reduces physical tension caused by anxiety.",
    "Anxiety often involves catastrophic thinking. Asking 'what is the realistic outcome?' helps interrupt the cycle.",
    "Exposure therapy gradually confronts feared situations, reducing avoidance and anxiety sensitivity over time.",
    "Behavioural activation is a core CBT technique for depression: scheduling small meaningful activities breaks inertia.",
    "Social connection, even brief, has measurable positive effects on mood and reduces feelings of isolation.",
    "Aerobic exercise for 30 minutes three times per week has antidepressant effects comparable to medication for mild-moderate depression.",
    "Sleep hygiene — consistent sleep/wake times, limiting screens before bed — significantly impacts mood regulation.",
    "Self-compassion means treating yourself with the same kindness you would offer a close friend who is struggling.",
    "Negative thought patterns in depression include all-or-nothing thinking, overgeneralisation, and personalisation.",
    "Setting tiny achievable goals (e.g. make your bed, drink water) builds momentum out of depressive episodes.",
    "Chronic stress elevates cortisol which, over time, affects immune function, memory, and mental health.",
    "Time-boxing tasks and setting clear work/rest boundaries helps prevent burnout from accumulating stress.",
    "Mindfulness meditation, practiced for 10 minutes daily, measurably reduces perceived stress over 8 weeks.",
    "Journaling thoughts and feelings externalises internal stress and helps identify recurring patterns.",
    "The STOP technique: Stop, Take a breath, Observe thoughts/feelings, Proceed with intention.",
    "Physical movement, even a 10-minute walk, lowers cortisol and raises endorphins within minutes.",
    "Insomnia is often perpetuated by anxiety about sleep itself. CBT-I is the gold-standard treatment.",
    "Avoiding caffeine after 2pm and keeping the bedroom cool and dark significantly improves sleep quality.",
    "Progressive relaxation and body scan meditations before bed reduce physiological arousal that blocks sleep.",
    "Consistent wake time — even on weekends — is the single most powerful lever for improving sleep quality.",
    "Grief is not linear. The stages (denial, anger, bargaining, depression, acceptance) can occur in any order.",
    "Allowing yourself to feel grief fully, rather than suppressing it, is associated with healthier long-term outcomes.",
    "Maintaining routines and small rituals provides stability and structure during periods of grief.",
    "Setting healthy boundaries in relationships protects emotional energy and reduces long-term resentment.",
    "Assertive communication — expressing needs calmly and directly — is distinct from aggressive or passive communication.",
    "Loneliness and poor social connection increase risk of depression and anxiety as much as many clinical factors.",
    "The four pillars of mental wellbeing: regular movement, social connection, adequate sleep, and meaningful activity.",
    "Gratitude journaling — three specific things per day — increases positive affect measurably over time.",
    "Asking for professional help is a sign of self-awareness and strength, not weakness.",
    "Small acts of self-care (a warm drink, stepping outside, music) signal safety to the nervous system.",
    "If someone is in immediate danger, they should call emergency services or go to the nearest emergency room.",
    "988 Suicide and Crisis Lifeline (US): free, confidential support 24/7 by call or text.",
    "Crisis Text Line: text HOME to 741741 for free crisis counselling via text.",
    "iCall India: 9152987821 — free mental health support helpline.",
    "Warning signs of a mental health crisis: inability to perform daily tasks, extreme mood swings, talk of self-harm.",
]

print(f"Seeding {len(KNOWLEDGE)} entries into Qdrant...")
print(f"Before: {collection_info()}")

metadata = [{"source": "seed_script", "index": i} for i in range(len(KNOWLEDGE))]
stored = store_texts(KNOWLEDGE, metadata_list=metadata)

print(f"\nDone. {stored}/{len(KNOWLEDGE)} entries stored.")
print(f"After:  {collection_info()}")