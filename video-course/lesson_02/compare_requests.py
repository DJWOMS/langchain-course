import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model


def ask_http(prompt, model_name, api_key, base_url):
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
    }
    request = Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urlopen(request, timeout=30) as response:
        result = json.load(response)
    return result["choices"][0]["message"]["content"]


def ask_langchain(prompt, model_name, api_key, base_url):
    model = init_chat_model(
        model=model_name,
        model_provider="openai",
        api_key=api_key,
        base_url=base_url,
        use_responses_api=False,
    )
    response = model.invoke(prompt)
    return response.text


def main():
    load_dotenv(Path(__file__).with_name(".env"))
    model_name = os.getenv("MODEL_NAME")
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("MODEL_BASE_URL")
    if not model_name or not api_key or api_key == "demo-key-not-valid" or not base_url:
        raise SystemExit("Заполните MODEL_NAME, OPENAI_API_KEY и MODEL_BASE_URL в .env.")

    scene = input("Опишите сцену: ").strip()
    if not scene:
        raise SystemExit("Введите описание сцены.")

    prompt = (
        "Назови до четырёх коротких звуков для озвучки этой сцены. "
        f"По одному звуку в строке, в порядке появления. Сцена: {scene}"
    )
    print(ask_http(prompt, model_name, api_key, base_url))
    print()
    print(ask_langchain(prompt, model_name, api_key, base_url))


if __name__ == "__main__":
    main()
