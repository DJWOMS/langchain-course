import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model


def build_model():
    load_dotenv(Path(__file__).with_name(".env"))

    model_name = os.getenv("MODEL_NAME")
    api_key = os.getenv("OPENAI_API_KEY")
    if not model_name or not api_key or api_key == "demo-key-not-valid":
        raise SystemExit("Заполните MODEL_NAME и OPENAI_API_KEY в .env.")

    return init_chat_model(
        model_name,
        model_provider="openai",
        api_key=api_key,
        base_url=os.getenv("MODEL_BASE_URL") or None,
    )


def main():
    model = build_model()
    scene = input("Опишите сцену: ").strip()
    if not scene:
        raise SystemExit("Введите описание сцены.")

    response = model.invoke(
        "Назови до четырёх коротких звуков для озвучки этой сцены. "
        f"По одному звуку в строке, в порядке появления. Сцена: {scene}"
    )
    print(response.text)


if __name__ == "__main__":
    main()
