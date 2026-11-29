from dataclasses import dataclass
from os import getenv
from pathlib import Path
from urllib.parse import urlsplit

import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "web_config.yaml"


@dataclass(frozen=True)
class WebConfig:
    index_dir: Path
    checkpoint_path: Path
    photo_dir: Path
    page_path: Path
    geocoder_url: str | None = None


def load_config() -> WebConfig:
    config_path = Path(getenv("GEOINT_CONFIG", str(DEFAULT_CONFIG_PATH))).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Файл конфигурации сайта не найден: {config_path}")
    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Ошибка YAML в {config_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"В {config_path} ожидаются настройки в формате ключ: значение")

    def read_path(key: str, env_name: str | None = None) -> Path:
        # Старые переменные окружения имеют приоритет над YAML.
        override = getenv(env_name) if env_name else None
        if override is not None:
            if not override.strip():
                raise ValueError(f"Переменная {env_name} не должна быть пустой")
            return Path(override).expanduser().resolve()

        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Укажите путь в поле '{key}' файла {config_path}")
        return (config_path.parent / Path(value).expanduser()).resolve()

    geocoder_url = data.get("geocoder_url")
    if geocoder_url is not None:
        url = urlsplit(geocoder_url) if isinstance(geocoder_url, str) else None
        if url is None or url.scheme not in {"http", "https"} or not url.hostname:
            raise ValueError(f"В поле 'geocoder_url' файла {config_path} укажите HTTP(S)-адрес или null")

    return WebConfig(
        index_dir=read_path("index_dir", "GEOINT_INDEX_DIR"),
        checkpoint_path=read_path("checkpoint_path", "GEOINT_CHECKPOINT"),
        photo_dir=read_path("photo_dir", "GEOINT_PHOTO_DIR"),
        page_path=read_path("page_path"),
        geocoder_url=geocoder_url,
    )
