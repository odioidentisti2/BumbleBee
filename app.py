import asyncio
import logging
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from itertools import islice
from urllib.parse import urlparse

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from typing import NoReturn

import bumblebee
import input_data

from pathlib import Path

## Globals
BASE_DIR = Path(__file__).resolve().parent
DEVICE_NAME = str(bumblebee.get_device())
EXPLAIN_BATCH_SIZE = 8


logger = logging.getLogger(__name__) 


log_queue: asyncio.Queue[str] = asyncio.Queue()


class QueueHandler(logging.Handler):
    """Feed the SSE log stream without losing records.

    Records are formatted on the emitting thread, then handed to the stream
    through `loop.call_soon_threadsafe` (training logs arrive on a worker
    thread). They are only removed from the queue once the streaming response
    is ready to send them, so a client disconnecting mid-stream cannot swallow
    them: they stay queued for the next connection.
    """

    def __init__(self, log_queue: asyncio.Queue[str]):
        super().__init__()
        self.setFormatter(logging.Formatter("%(message)s"))
        self.addFilter(lambda record: record.levelno == logging.INFO)  # INFO only in console!
        self.log_queue = log_queue
        self.loop: asyncio.AbstractEventLoop | None = None

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = self.format(record)
        except Exception:
            self.handleError(record)
            return
        if self.loop is None:  # Startup not reached yet: no consumer, no loop needed
            self.log_queue.put_nowait(message)
        else:
            self.loop.call_soon_threadsafe(self.log_queue.put_nowait, message)


queue_handler = QueueHandler(log_queue)
queue_handler.setLevel(logging.INFO)  # DEBUG stays on the terminal only
logging.getLogger().addHandler(queue_handler)


@asynccontextmanager
async def lifespan(_: FastAPI):
    queue_handler.loop = asyncio.get_running_loop()
    yield


app = FastAPI(title="Tox-BumbleBee", lifespan=lifespan)

app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static",
)

templates = Jinja2Templates(directory=BASE_DIR / "templates")


@dataclass
class AppSession:
    model: object = None
    trained: bool = False
    testset: object = None
    explainers: list = field(default_factory=list)  # for _explainer_page properties
    stream: object = None                      # cursor over bumblebee.GUI_explain()
    shown: dict = field(default_factory=dict)  # explainer name -> accumulated molecules

session = AppSession()


explain_lock = threading.Lock()  # a generator cannot be resumed from two threads


def arrival_path(request: Request) -> str:
    return urlparse(request.headers.get("referer", "")).path.rstrip("/") or "/"


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request,
         "device": str(DEVICE_NAME)},
    )

@app.get("/train", response_class=HTMLResponse)
def train(request: Request):
    return templates.TemplateResponse(
        "train.html",
        {"request": request,
         "device": str(DEVICE_NAME),
         "train_cfg": bumblebee.TrainConfig(),
         "source": arrival_path(request)},
    )

@app.get("/test", response_class=HTMLResponse)
def test(request: Request):
    return templates.TemplateResponse(
        "test.html",
        {"request": request,
         "device": str(DEVICE_NAME),
         "source": arrival_path(request),
         "has_trained_model": session.trained},
    )

@app.get("/explain", response_class=HTMLResponse)
def explain(request: Request):
    if session.testset is None: raise HTTPException(400, "Run a test first")
    session.explainers, session.stream = bumblebee.GUI_explain(session.model, session.testset, EXPLAIN_BATCH_SIZE)
    session.shown = {}
    return _explainer_page(request)


def legend(binary_map=None, flipped=False) -> dict:
    """Colour-map legend: labels and values at the low and high ends."""
    if not binary_map:
        return {"is_binary": False, "low_label": "-", "high_label": "+", "flipped": flipped}
    low, high = sorted(binary_map, key=binary_map.get)
    return {"is_binary": True, "low_label": low, "high_label": high,
            "low_value": binary_map[low], "high_value": binary_map[high],
            "flipped": flipped}


def _explainer_page(request: Request):
    with explain_lock:
        for payload in islice(session.stream, EXPLAIN_BATCH_SIZE):
            for name, block in payload.items():
                session.shown.setdefault(name, []).append(block)
    e_properties = {k: v for e in session.explainers \
                  for k, v in e.properties().items()}
    return templates.TemplateResponse(
        "explainer.html",
        {"request": request,
         "device": str(DEVICE_NAME),
         "explanations": session.shown,
         "legend": legend(session.model.binary_map, session.model.flip_colors),
         "baseline": e_properties["baseline"]},
    )


@app.get("/explain/next", response_class=HTMLResponse)
def explain_next(request: Request):
    return _explainer_page(request)


@app.post("/api/train")
def run_training(body: dict):
    train_info = body["trainingset"]
    val_info = body.get("validationset")
    try:
        config = bumblebee.TrainConfig(**body.get("train_config", {}))
        # Load trainingset
        trainingset = bumblebee.load_dataset(
            train_info['file_name'],
            train_info['csv_headers'],
            kind="Training",
        )
        # Load validation set
        val_set = None
        if val_info:
            val_set = bumblebee.load_dataset(
                val_info['file_name'],
                val_info['csv_headers'],
                kind="Validation",
            )
        # Train
        model = bumblebee.train(trainingset,
            val_set=val_set,
            binary_map=train_info["binary_map"],
            config=config,
        )
        model.flip_colors = train_info["flip_colors"]
        bumblebee.save(model, train_info['file_name'] + ".pt")  # DEBUG
    except Exception as exc:
        show_exception(exc)
    session.model = model
    session.trained = True
    return {"success": True, "message": "Training completed"}


@app.post("/api/test")
def run_testing(body: dict):
    test_info = body["testset"]
    model_name = body["model"]
    try:
        if model_name != "FROM TRAIN PAGE":
            session.model = bumblebee.load(model_name)
            session.trained = False
        testset = bumblebee.load_dataset(
            test_info['file_name'],
            test_info['csv_headers'],
            kind="Test")
        bumblebee.test(testset, session.model)
    except Exception as exc:
        show_exception(exc)
    session.testset = testset
    return {"success": True}


@app.post("/api/csv/preview")
def csv_preview(body: dict):
    limit = 100
    try:
        path = bumblebee.get_path(body["file_name"])
        columns, total_rows = input_data.preview_csv(path, limit)
        for col in columns:
            if col['is_binary']:
                low, high = col['distinct_labels']
                col['legend'] = legend({low: bumblebee.BINARY_VALUES[0],
                                        high: bumblebee.BINARY_VALUES[1]})
    except Exception as exc:
        show_exception(exc)
    return {"columns": columns,
            'total_rows': total_rows}


# Output console
@app.get("/api/logs")
async def stream_logs():
    async def event_stream():
        while True:
            message = await log_queue.get()
            for line in message.splitlines() or [""]:
                yield f"data: {line}\ndata: \n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# Exceptions
def show_exception(exc: Exception) -> NoReturn:
    logger.error("Request failed: %s", exc, exc_info=exc)
    raise HTTPException(status_code=500, detail=str(exc) or exc.__class__.__name__) from exc

# Errors outside a try block
@app.exception_handler(Exception)
async def unhandled_error(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": str(exc) or exc.__class__.__name__})



# DEBUG ONLY!!!!
@app.middleware("http")
async def revalidate_static(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


if __name__ == "__main__":
    # threading.Timer(1.0, open_browser).start()

    import os
    uvicorn.run(
        app,
        host=os.getenv("BUMBLEBEE_HOST", "127.0.0.1"),
        port=int(os.getenv("BUMBLEBEE_PORT", "8000")),
        reload=False,
    )