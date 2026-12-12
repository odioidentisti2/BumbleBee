import asyncio
import html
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
BASE_DIR = Path(__file__).resolve().parent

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
    stream: object = None                      # cursor over bumblebee.GUI_explain()
    shown: dict = field(default_factory=dict)  # explainer name -> accumulated molecules

session = AppSession()


DEVICE_NAME = bumblebee.init_device()
EXPLAIN_PAGE = 5  # molecules rendered per page
explain_lock = threading.Lock()  # a generator cannot be resumed from two threads


def arrival_path(request: Request) -> str:
    return urlparse(request.headers.get("referer", "")).path.rstrip("/") or "/"


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request,
         "device": DEVICE_NAME},
    )

@app.get("/train", response_class=HTMLResponse)
def train(request: Request):
    return templates.TemplateResponse(
        "train.html",
        {"request": request,
         "device": DEVICE_NAME,
         "source": arrival_path(request)},
    )

@app.get("/test", response_class=HTMLResponse)
def test(request: Request):
    return templates.TemplateResponse(
        "test.html",
        {"request": request,
         "device": DEVICE_NAME,
         "source": arrival_path(request),
         "has_trained_model": session.trained},
    )

@app.get("/explain", response_class=HTMLResponse)
def explain(request: Request):
    if session.testset is None: raise HTTPException(400, "Run a test first")
    session.stream = bumblebee.GUI_explain(session.model, session.testset)  # fresh cursor
    session.shown = {}
    return _explainer_page(request)


def _legend(model, shown) -> dict:
    """Colour-map legend for the explainer page (IG only, for now)."""
    binary_map = getattr(model, "binary_map", None)
    if binary_map:
        low = next((k for k, v in binary_map.items() if v == -1), "")
        high = next((k for k, v in binary_map.items() if v == 1), "")
        return {"is_binary": True, "low_label": low, "high_label": high, "mid": "0", "flipped": False}
    blocks = shown.get("Integrated Gradients") or []
    baseline = blocks[0].get("baseline") if blocks else None
    return {
        "is_binary": False,
        "low_label": "-",
        "high_label": "+",
        "mid": "--" if baseline is None else f"{baseline:.2f}",
        "flipped": model.flip_colors,
    }


def _explainer_page(request: Request):
    with explain_lock:
        for payload in islice(session.stream, EXPLAIN_PAGE):
            for name, block in payload.items():
                session.shown.setdefault(name, []).append(block)
    return templates.TemplateResponse(
        "explainer.html",
        {"request": request,
         "device": DEVICE_NAME,
         "explanations": session.shown,
         "legend": _legend(session.model, session.shown)},
    )


@app.get("/explain/next", response_class=HTMLResponse)
def explain_next(request: Request):
    return _explainer_page(request)


@app.post("/api/train")
def run_training(body: dict):
    dataset_info = body["dataset_info"]
    csv_headers = body["csv_headers"]
    try:
        trainingset = bumblebee.load_dataset(
            dataset_info['file_name'],
            csv_headers,
            kind="Training"
            )
        session.model = bumblebee.train(
            trainingset,
            binary_map=dataset_info["binary_map"],
            flip_colors=dataset_info["flip_colors"],
        )
    except Exception as exc:
        show_exception(exc)
    session.trained = True
    return {"success": True, "message": "Training completed"}


@app.post("/api/test")
def run_testing(body: dict):
    dataset_info = body["dataset_info"]
    csv_headers = body["csv_headers"]
    model_name = body["model_name"]
    try:
        if model_name != "FROM TRAIN PAGE":
            session.model = bumblebee.load(model_name)
            session.trained = False
        testset = bumblebee.load_dataset(
            dataset_info['file_name'],
            csv_headers,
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
        columns = input_data.preview_csv(path, limit)
    except Exception as exc:
        show_exception(exc)
    return {"columns": columns,
            'limit' : limit}


# Output console
@app.get("/api/logs")
async def stream_logs():
    async def event_stream():
        while True:
            message = await log_queue.get()
            for line in message.splitlines() or [""]:
                yield f"data: {html.escape(line)}\ndata: \n\n"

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