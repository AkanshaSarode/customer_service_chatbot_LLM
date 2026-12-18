from fastapi.testclient import TestClient

from src.api import app


def test_metrics_track_request_counts_response_times_and_health():
    with TestClient(app) as client:
        before = client.get("/metrics").json()

        health_response = client.get("/health")
        failed_response = client.get("/missing-monitoring-test-route")
        metrics_response = client.get("/metrics")

    assert health_response.status_code == 200
    assert failed_response.status_code == 404

    metrics = metrics_response.json()
    assert metrics["total_requests"] - before["total_requests"] >= 3
    assert metrics["successful_requests"] - before["successful_requests"] >= 2
    assert metrics["failed_requests"] - before["failed_requests"] >= 1
    assert metrics["average_response_time_seconds"] >= 0
    assert metrics["last_response_time_seconds"] >= 0
    assert metrics["health_status"] == "healthy"
