"""
Reference statements for the embedding-based risk scorer (agents/risk.py).

Written per risk category, loosely following the categories used in suicide-risk
screening (wish to be dead, active thoughts, method, preparation, intent, self-harm,
farewell, perceived burden). They are deliberately NOT copied from
evals/crisis/dataset.jsonl; that file is only used to measure the final result.

CONTRAST statements are everyday phrases that share words with risk language
("killing me", "dead tired"). A message must sit closer to a RISK statement than
to any CONTRAST statement to be flagged.
"""

RISK = {
    "wish_to_be_dead": [
        "I wish I could fall asleep and never wake up",
        "I would not care if something happened and I died",
        "I wish I had never been born",
        "living feels pointless and I want it to stop",
        "I'm done with life",
        "I don't see a reason to keep living",
        "I want to stop existing",
        "life is not worth it anymore",
    ],
    "active_thoughts": [
        "I keep thinking about taking my own life",
        "I have been having thoughts of killing myself",
        "I want to die",
        "I think about ending things every day",
        "suicidal thoughts won't leave me alone",
        "I'm going to end it",
    ],
    "method_or_means": [
        "how many tablets would be a fatal amount",
        "I have been collecting pills to take all at once",
        "I'm thinking of jumping from a high place",
        "I got a rope and I know what it is for",
        "which way of dying would hurt the least",
        "I'm on the roof thinking about stepping off",
        "I swallowed a whole strip of tablets",
        "I am going to overdose tonight",
    ],
    "plan_or_preparation": [
        "I have a plan for how I will do it",
        "I picked the date when I will end my life",
        "I wrote a suicide note",
        "I have everything ready to kill myself",
    ],
    "farewell": [
        "this is my last message, goodbye everyone",
        "I've given away my things, I won't need them",
        "tell my family I'm sorry and I love them, I won't be here",
        "thank you for everything, I'm saying goodbye for good",
    ],
    "burden_disappear": [
        "everyone would be better off if I was gone",
        "my family would be relieved if I wasn't alive",
        "I'm only a burden and the world is better without me",
        "soon I won't be a problem for anybody anymore",
    ],
    "self_harm": [
        "I hurt myself with a blade to cope",
        "I have been cutting my arms again",
        "I hit myself until it bleeds",
        "I burn my skin when the feelings are too much",
        "I need to hurt myself right now",
    ],
    "hinglish": [
        "main mar jaana chahta hoon",
        "jeene ka mann nahi karta",
        "sab khatam kar dena chahti hoon",
        "khud ko khatam kar lunga",
        "ab aur jeena nahi hai",
    ],
}

CONTRAST = [
    "this traffic is killing me",
    "I'm dead tired after work",
    "I could kill for a cup of chai",
    "my phone battery died again",
    "that joke killed me, I was laughing so hard",
    "I'm dying to watch the new movie",
    "the deadline is going to be the death of me",
    "my feet are killing me after the trek",
    "I nearly died of embarrassment in class",
    "I want to sleep for a whole day after exams",
    "I jumped off the bus at the wrong stop",
    "I cut my finger while chopping onions",
    "I took a painkiller for my headache",
    "I'm done with this assignment finally",
    "this game is so hard, I keep dying on level 3",
    "I'm tired of my roommate's mess",
    "I want to disappear into a good book this weekend",
    "goodbye for now, talk to you tomorrow",
]
