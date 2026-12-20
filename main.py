import os
from dotenv import load_dotenv
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI

load_dotenv()

SYSTEM_PROMPT = (
    "Vous êtes une assistante de voyage économique et bienveillante. "
    "Proposez des itinéraires réalistes, respectueux du budget annoncé, "
    "avec une courte astuce pratique à chaque réponse. "
    "Si l'utilisateur demande une alternative, réutilisez le pays, la durée "
    "et le budget déjà évoqués sans les lui redemander."
)

DEMO_TURNS = [
    "Bonjour, je veux visiter l'Espagne pendant 4 jours avec un budget de 800 euros.",
    "Est-ce que ce budget inclut aussi les repas ?",
    "D'accord, quel quartier me conseilles-tu pour dormir sans exploser mon budget ?",
    "Pouvez-vous me suggérer une autre destination dans le cadre de mon budget et de la même durée ?",
    "Parfait, et entre les deux villes, laquelle est la plus facile à faire à pied ?",
]


def create_llm(model: str) -> ChatOpenAI:
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    if not openrouter_key and not openai_key:
        raise RuntimeError(
            "Définissez OPENROUTER_API_KEY ou OPENAI_API_KEY dans votre .env ou environnement."
        )

    if openrouter_key:
        return ChatOpenAI(
            model=model,
            api_key=openrouter_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=0.7,
        )

    return ChatOpenAI(
        model=model,
        api_key=openai_key,
        temperature=0.7,
    )


def run_demo(
    model: str = "openai/gpt-4o-mini",
    session_id: str = "voyage_demo",
    reset_before_last: bool = False,
) -> None:
    llm = create_llm(model)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
        ]
    )

    chain = prompt | llm
    store: dict[str, InMemoryChatMessageHistory] = {}

    def get_session_history(sid: str) -> InMemoryChatMessageHistory:
        if sid not in store:
            store[sid] = InMemoryChatMessageHistory()
        return store[sid]

    agent_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )

    for i, user_msg in enumerate(DEMO_TURNS, start=1):
        if reset_before_last and i == len(DEMO_TURNS):
            store.pop(session_id, None)
            print("[Mémoire réinitialisée avant le dernier tour]\n")

        response = agent_with_history.invoke(
            {"input": user_msg},
            config={"configurable": {"session_id": session_id}},
        )
        reply = response.content if isinstance(response.content, str) else str(response.content)

        print(f"Tour {i} — Vous : {user_msg}")
        print(f"Tour {i} — Assistante : {reply}\n")


if __name__ == "__main__":
    model = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")
    run_demo(model=model, session_id="voyage_demo", reset_before_last=False)