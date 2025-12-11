from agent.state import AgentState
from agent.graph import buildDynamicGraph


def main():
    print("Агент запущен введи запрос или exit чтобы выйти")

    while True:
        query = input("\n>>> ").strip()
        if query in ("exit", "quit"):
            break
        if not query:
            continue

        app, intents = buildDynamicGraph(query)
        
        state = AgentState(user_query=query, detected_intents=intents).model_dump()
        finalState = app.invoke(state)

        print("\nИнтенты", finalState["detected_intents"])
        print("\nОтвет")
        print(finalState["final_answer"])


if __name__ == "__main__":
    main()
