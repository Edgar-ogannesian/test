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

        state = AgentState(userQuery=query, detectedIntents=intents).model_dump()
        finalState = app.invoke(state)

        print("\nИнтенты", finalState["detectedIntents"])
        print("\nОтвет")
        print(finalState["finalAnswer"])


if __name__ == "__main__":
    main()
