"""Отдельная 3D-версия. Переиспользует модель и индекс, но не другие сайты."""

from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

import yaml
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


ROOT = Path(__file__).resolve().parent
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def photo_path(root: Path, value: str) -> Path | None:
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    try:
        path = (root / relative).resolve(strict=True)
        if path.is_relative_to(root) and path.suffix.lower() in PHOTO_SUFFIXES and path.is_file():
            return path
    except (OSError, ValueError, RuntimeError):
        pass
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("desk3d/config.yaml: ожидаются настройки в формате ключ: значение")

    def path_for(key: str) -> Path:
        value = config.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"desk3d/config.yaml: укажите путь в поле '{key}'")
        return (ROOT / Path(value).expanduser()).resolve()

    state = app.state
    index_dir = path_for("index_dir")
    checkpoint = path_for("checkpoint_path")
    state.index = None
    if (index_dir / "manifest.json").is_file() and checkpoint.is_file():
        from src.models.extract import load_model
        from src.search import PlaceIndex

        state.index = PlaceIndex.load(index_dir)
        state.model = load_model(checkpoint, descriptor_dim=state.index.dimension)
    state.photo_dir = path_for("photo_dir")
    state.mapillary = config.get("mapillary_attribution") is True
    yield


app = FastAPI(title="Стол поиска · 3D", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=ROOT / "static"), name="assets")


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(ROOT / "index.html")


@app.get("/api/credits/photos")
def credits_photos(request: Request):
    root = request.app.state.photo_dir
    urls = []
    if not root.is_dir():
        return urls

    # The downloader stores JPGs either directly in photo_dir or under images/<shard>.
    def candidates():
        yield from root.iterdir()
        images = root / "images"
        if images.is_dir() and not images.is_symlink():
            for directory, _, files in images.walk():
                for name in files:
                    yield directory / name

    for path in candidates():
        if path.suffix.lower() not in PHOTO_SUFFIXES:
            continue
        relative = path.relative_to(root).as_posix()
        if photo_path(root, relative):
            urls.append("/photos/" + quote(relative))
            if len(urls) == 5:
                break
    return urls


@app.post("/api/locate")
def locate(request: Request, file: UploadFile = File(...)):
    state = request.app.state
    if state.index is None:
        raise HTTPException(503, "Для поиска нужны индекс и веса модели. Стол и титры доступны.")
    from PIL import Image
    from src.models.extract import extract_image

    if file.size is not None and file.size > 15 * 1024 * 1024:
        raise HTTPException(413, "Размер фото должен быть не больше 15 МБ.")
    try:
        with Image.open(file.file) as uploaded:
            image = uploaded.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "Не удалось прочитать фото. Попробуйте другой файл.") from exc

    vector = extract_image(state.model, image)
    matches = []
    for hit in state.index.search(vector, k=5)[0]:
        row = hit.metadata
        photo = photo_path(state.photo_dir, row["path"])
        matches.append({
            "rank": hit.rank,
            "lat": row["lat"],
            "lon": row["lon"],
            "similarity": hit.similarity,
            "photo": "/photos/" + quote(photo.relative_to(state.photo_dir).as_posix()) if photo else None,
            "source": "https://www.mapillary.com/app/?pKey=" + row["image_id"]
            if state.mapillary and row["image_id"].isdigit() else None,
        })
    return {"matches": matches}


@app.get("/photos/{path:path}", include_in_schema=False)
def photos(request: Request, path: str):
    photo = photo_path(request.app.state.photo_dir, path)
    if photo is None:
        raise HTTPException(404, "Снимок не найден.")
    return FileResponse(photo, headers={"X-Content-Type-Options": "nosniff"})
