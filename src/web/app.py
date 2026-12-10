from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from src.models.extract import extract_image, load_model
from src.search import PlaceIndex
from src.web.config import load_config
from src.web.geocoding import GeocoderUnavailable, ReverseGeocoder


PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _photo_file(root: Path, path: str) -> Path | None:
    relative = Path(path)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    try:
        file = (root / relative).resolve(strict=True)
        if file.is_relative_to(root) and file.suffix.lower() in PHOTO_SUFFIXES and file.is_file():
            return file
    except (OSError, RuntimeError, ValueError):
        pass
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = load_config()
    if not config.page_path.is_file():
        raise FileNotFoundError(f"Файл страницы сайта не найден: {config.page_path} (настройка page_path)")
    app.state.config = config
    app.state.geocoder = ReverseGeocoder(config.geocoder_url) if config.geocoder_url else None

    # Загружаем один раз при старте сервера, а не на каждый запрос.
    app.state.index = PlaceIndex.load(config.index_dir)
    app.state.model = load_model(
        checkpoint_path=config.checkpoint_path,
        descriptor_dim=app.state.index.dimension,
    )
    yield


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=Path(__file__).resolve().parent / "static"), name="static")


@app.post("/api/locate")
async def locate(
    request: Request,
    file: UploadFile = File(...),
    k: int = Query(default=5, ge=1, le=20),
    min_similarity: float | None = Query(default=None, ge=-1.0, le=1.0),
):
    try:
        with Image.open(file.file) as uploaded:
            image = uploaded.convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "Не удалось прочитать изображение") from exc

    vector = extract_image(request.app.state.model, image)
    photo_dir = request.app.state.config.photo_dir
    matches = []
    for match in request.app.state.index.search(vector, k=k)[0]:
        if min_similarity is not None and match.similarity < min_similarity:
            break  # Остальные результаты имеют не большее сходство.
        photo = _photo_file(photo_dir, match.metadata["path"])
        matches.append({
            "rank": match.rank,
            "lat": match.metadata["lat"],
            "lon": match.metadata["lon"],
            "similarity": match.similarity,
            "photo": "/photos/" + quote(photo.relative_to(photo_dir).as_posix()) if photo else None,
        })
    return {"matches": matches, "addresses_enabled": request.app.state.geocoder is not None}


@app.get("/api/address")
async def address(
    request: Request,
    lat: float = Query(ge=-90.0, le=90.0),
    lon: float = Query(ge=-180.0, le=180.0),
):
    geocoder = request.app.state.geocoder
    if geocoder is None:
        raise HTTPException(503, "Определение адресов отключено")
    try:
        return {"address": await geocoder.lookup(lat, lon)}
    except GeocoderUnavailable as exc:
        raise HTTPException(503, "Сервис адресов временно недоступен") from exc


@app.get("/photos/{path:path}")
def show_photo(request: Request, path: str):
    photo = _photo_file(request.app.state.config.photo_dir, path)
    if photo is None:
        raise HTTPException(404, "Фото не найдено")
    return FileResponse(photo, headers={"X-Content-Type-Options": "nosniff"})


@app.get("/")
def page(request: Request):
    # HTML читается с диска при каждом запросе, но без этого заголовка
    # браузер может показать закэшированную старую версию страницы.
    return FileResponse(
        request.app.state.config.page_path,
        headers={"Cache-Control": "no-cache"},
    )

