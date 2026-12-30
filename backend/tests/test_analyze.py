import pytest
from fastapi.testclient import TestClient
from fastapi import HTTPException

from main import app
from services.s3_service import S3Service


client = TestClient(app)


def test_root_health_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "AKASHA API is running"


def test_status_endpoint_is_read_only():
    response = client.get("/api/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "AKASHA API running"
    assert "qwen_configured" in payload
    assert "aws_configured" in payload


@pytest.mark.parametrize(
    "object_key",
    [
        "users/user-123/imagery/image.png",
        "users/user-123/imagery/scene_2026.tif",
    ],
)
def test_s3_object_key_accepts_relative_user_paths(object_key):
    assert S3Service().validate_object_key(object_key) == object_key


@pytest.mark.parametrize(
    "object_key",
    [
        "",
        "/users/user-123/imagery/image.png",
        "../private/image.png",
        "users/../../other-user/image.png",
        "users/user-123/imagery/\x00image.png",
    ],
)
def test_s3_object_key_rejects_unsafe_paths(object_key):
    with pytest.raises(HTTPException) as error:
        S3Service().validate_object_key(object_key)
    assert error.value.status_code == 400
