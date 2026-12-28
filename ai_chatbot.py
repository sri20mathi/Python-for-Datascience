import csv

# Basic rule-based AI chatbot using a CSV knowledge base.
def load_knowledge(filename):
    with open(filename, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def get_response(message, knowledge):
    message = message.lower()
    for item in knowledge:
        if item["question_keyword"].lower() in message:
            return item["response"]
    return "Sorry, I do not know that yet. Please contact the coordinator."

knowledge = load_knowledge("chatbot_knowledge.csv")
print("Student Help Assistant (type exit to stop)")
while True:
    question = input("You: ").strip()
    if question.lower() in ("exit", "quit"):
        print("Bot: Goodbye!")
        break
    print("Bot:", get_response(question, knowledge))
