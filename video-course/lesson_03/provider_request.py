from pathlib import Path

from dotenv import dotenv_values
from langchain.chat_models import init_chat_model


DEFAULT_API_URLS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
}


def build_model(settings):
    provider = settings.get("MODEL_PROVIDER")
    if provider not in DEFAULT_API_URLS:
        raise SystemExit("Для MODEL_PROVIDER укажите openai или anthropic.")

    model_name = settings.get("MODEL_NAME")
    api_key = settings.get("MODEL_API_KEY")
    if not model_name or not api_key or api_key == "demo-key-not-valid":
        raise SystemExit("Заполните MODEL_NAME и MODEL_API_KEY в .env.")

    base_url = settings.get("MODEL_BASE_URL") or DEFAULT_API_URLS[provider]
    options = {}
    if provider == "openai":
        options["use_responses_api"] = False

    return init_chat_model(
        model=model_name,
        model_provider=provider,
        api_key=api_key,
        base_url=base_url,
        **options,
    )


def main():
    settings = dotenv_values(Path(__file__).with_name(".env"))
    model = build_model(settings)

    scene = input("Опишите сцену: ").strip()
    if not scene:
        raise SystemExit("Введите описание сцены.")

    prompt = (
        "Назови до четырёх коротких звуков для озвучки этой сцены. "
        f"По одному звуку в строке, в порядке появления. Сцена: {scene}"
    )
    response = model.invoke(prompt)
    print(response.text)


if __name__ == "__main__":
    main()
