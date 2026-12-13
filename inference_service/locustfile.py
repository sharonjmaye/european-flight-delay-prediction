import os
import json
import random

from locust import HttpUser, task, constant

with open(os.environ["FLIGHT_REQUESTS_FILE"]) as f:
    flight_requests = json.load(f)


class FlightPredictionUser(HttpUser):

    wait_time = constant(0)

    @task
    def predict_flight(self):

        request = random.choice(flight_requests)

        self.client.post(
            "/predict",
            json=request,
            name="/predict",
            timeout=30
        )