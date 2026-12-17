from fastapi import APIRouter, UploadFile, File, HTTPException
from PIL import Image
from io import BytesIO

from backend.app.services.prediction_service import PredictionService
from backend.app.services.inference_scheduler import InferenceScheduler

router = APIRouter()

# Initialise the existing CNN prediction service
prediction_service = PredictionService()

# Create the scheduler using the existing CNN service
scheduler = InferenceScheduler(prediction_service,
    max_queue_size=50)


@router.post("/predict")
async def predict_animal(file: UploadFile = File(...)):

    try:

        image_bytes = await file.read()
        image = Image.open(BytesIO(image_bytes))

        # Submit the image to the scheduler
        result = await scheduler.submit(image)

        return {
            "filename": file.filename,
            "prediction": result
        }

    except RuntimeError as error:

        if "queue is full" in str(error).lower():
            raise HTTPException(status_code=503, detail=str(error))

        raise HTTPException(
            status_code=400,
            detail=f"Image prediction failed: {str(error)}"
        )

    except Exception as error:

        raise HTTPException(
            status_code=400,
            detail=f"Image prediction failed: {str(error)}"
        )


@router.get("/monitoring/metrics")
async def get_monitoring_metrics():

    return scheduler.get_metrics()