from contextlib import asynccontextmanager
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from PIL import Image
from fastapi.responses import FileResponse
from src.models.extract import extract_image, load_model
from src.search import PlaceIndex


@asynccontextmanager
async def lifespan(app: FastAPI):

    # Загружаем один раз при старте сервера, а не на каждый запрос.
    app.state.index = PlaceIndex.load("artifacts/index/ufa")
    app.state.model = load_model(
        checkpoint_path="checkpoints/mixvpr_best.pt",
        descriptor_dim=app.state.index.dimension,
    )
    yield


app = FastAPI(lifespan=lifespan)

@app.post("/api/locate")
async def locate(
    request: Request,
    file: UploadFile = File(...),
    k: int = Query(default=5, ge=1, le=20),
):
    try:
        with Image.open(file.file) as uploaded:
            image = uploaded.convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "Не удалось прочитать изображение") from exc
    
    vector = extract_image(request.app.state.model, image)
    matches = request.app.state.index.search(vector, k=k)[0]

    

    return {
        "matches": [
            {
                "rank": match.rank,
                "lat": match.metadata["lat"],
                "lon": match.metadata["lon"],
                "similarity": match.similarity,
            }
            for match in matches
        ]
    }

@app.get("/")
def page():
    return FileResponse("src/web/static/index.html")

