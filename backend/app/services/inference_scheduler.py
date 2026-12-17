import asyncio
import time
import uuid

from dataclasses import dataclass
from PIL import Image


@dataclass
class PredictionRequest:
    request_id: str
    image: Image.Image
    future: asyncio.Future
    submitted_at: float


class InferenceScheduler:

    def __init__(self, prediction_service, max_queue_size=50):

        self.prediction_service = prediction_service

        # Queue with a maximum capacity of 50 requests
        self.queue = asyncio.Queue(maxsize=max_queue_size)

        # Background worker configuration
        self.worker_tasks = []
        self.max_workers = 3

        # Request counters
        self.total_requests = 0
        self.total_queued_requests = 0
        self.completed_requests = 0
        self.failed_requests = 0

        # Queue monitoring
        self.peak_queue_size = 0
        self.processing_requests = 0

        # Performance measurements
        self.total_queue_wait = 0.0
        self.queue_wait_samples = 0
        self.total_inference_time = 0.0

        self.start_time = time.perf_counter()

    # Start background workers
    async def start(self):

        if not self.worker_tasks:

            self.worker_tasks = [
                asyncio.create_task(self.worker())
                for _ in range(self.max_workers)
            ]

    # Stop background workers
    async def stop(self):

        if self.worker_tasks:

            # Wait until all queued requests are processed
            await self.queue.join()

            # Cancel all background workers
            for task in self.worker_tasks:
                task.cancel()

            await asyncio.gather(
                *self.worker_tasks,
                return_exceptions=True
            )

            self.worker_tasks = []

    # Submit an image prediction request
    async def submit(self, image: Image.Image):

        self.total_requests += 1

        loop = asyncio.get_running_loop()

        future = loop.create_future()

        request = PredictionRequest(
            request_id=str(uuid.uuid4()),
            image=image,
            future=future,
            submitted_at=time.perf_counter()
        )

        try:

            # Add request to the queue
            self.queue.put_nowait(request)

            self.total_queued_requests += 1

            # Track peak queue size
            self.peak_queue_size = max(
                self.peak_queue_size,
                self.queue.qsize()
            )

        except asyncio.QueueFull:

            self.failed_requests += 1

            raise RuntimeError("Inference queue is full")

        # Wait for prediction result
        return await future

    # Background worker
    async def worker(self):

        while True:

            # Retrieve the next request
            request = await self.queue.get()

            self.processing_requests += 1

            start_inference = time.perf_counter()

            # Calculate queue waiting time
            queue_wait = (
                start_inference - request.submitted_at
            )

            self.total_queue_wait += queue_wait
            self.queue_wait_samples += 1

            try:

                # Execute CNN inference in a separate thread
                result = await asyncio.to_thread(
                    self.prediction_service.predict,
                    request.image
                )

                # Calculate inference time
                inference_time = (
                    time.perf_counter() - start_inference
                )

                self.total_inference_time += inference_time

                self.completed_requests += 1

                if not request.future.done():
                    request.future.set_result(result)

            except Exception as error:

                self.failed_requests += 1

                if not request.future.done():
                    request.future.set_exception(error)

            finally:

                # Update processing count
                self.processing_requests -= 1

                # Mark request as completed in the queue
                self.queue.task_done()

    # Return scheduler performance metrics
    def get_metrics(self):

        elapsed = time.perf_counter() - self.start_time

        return {

            "total_requests": self.total_requests,

            "total_queued_requests": self.total_queued_requests,

            "waiting_requests": self.queue.qsize(),

            "processing_requests": self.processing_requests,

            "completed_requests": self.completed_requests,

            "failed_requests": self.failed_requests,

            "peak_queue_size": self.peak_queue_size,

            "average_queue_wait_ms": round(
                (
                    self.total_queue_wait /
                    self.queue_wait_samples
                ) * 1000, 2
            ) if self.queue_wait_samples else 0,

            "average_inference_time_ms": round(
                (
                    self.total_inference_time /
                    self.completed_requests
                ) * 1000, 2
            ) if self.completed_requests else 0,

            "throughput_requests_per_second": round(
                self.completed_requests / elapsed, 2
            ) if elapsed > 0 else 0

        }