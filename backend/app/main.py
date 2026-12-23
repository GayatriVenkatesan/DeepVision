from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.routes.prediction import router as prediction_router
from backend.app.routes.prediction import scheduler


@asynccontextmanager
async def lifespan(app: FastAPI):

    # Start the inference scheduler
    await scheduler.start()

    print("CNN Inference Scheduler Started")

    yield

    # Stop the scheduler during shutdown
    await scheduler.stop()

    print("CNN Inference Scheduler Stopped")


app = FastAPI(
    title="DeepVision Animal Classification API",
    description="CNN-based animal classification with request scheduling and monitoring",
    version="2.0.0",
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
   allow_origins=[
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "https://deep-vision-bice.vercel.app"
],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():

    return {
        "message": "Welcome to DeepVision API"
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy"
    }


app.include_router(prediction_router)
