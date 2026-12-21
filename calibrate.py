from workflow import index

relevant = [
    "אילו טכנולוגיות משמשות בפרויקט?",
    "מה הכללים לגבי טיפול בשגיאות?",
    "איך כותבים בדיקות יחידה?",
    "איך מאורגנות התיקיות בפרויקט?",
]
irrelevant = [
    "מה מתכון לעוגת שוקולד?",
    "מי זכה במונדיאל?",
    "מה מזג האוויר מחר?",
    "כמה עולה דירה בתל אביב?",
]

retriever = index.as_retriever(similarity_top_k=5)

for label, questions in [("RELEVANT", relevant), ("IRRELEVANT", irrelevant)]:
    print(label)
    for q in questions:
        nodes = retriever.retrieve(q)
        print(f"  {max(n.score for n in nodes):.2f}  {q}")