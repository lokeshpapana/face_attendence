from fastapi.testclient import TestClient

from app import app
from face_verifier import FaceVerificationError, FaceVerifier


class FakeBackend:
    def encode(self, image_bytes: bytes) -> bytes:
        return image_bytes

    def distance(self, reference: bytes, probe: bytes) -> float:
        return 0.25 if reference == probe else 0.8


def test_matching_images_are_verified() -> None:
    result = FaceVerifier(FakeBackend()).verify(b"same", b"same")
    assert result.as_dict() == {"verified": True, "distance": 0.25, "tolerance": 0.6}


def test_different_images_are_rejected() -> None:
    result = FaceVerifier(FakeBackend()).verify(b"a", b"b")
    assert result.matched is False


def test_invalid_tolerance_is_rejected() -> None:
    try:
        FaceVerifier(FakeBackend()).verify(b"a", b"b", tolerance=0)
    except FaceVerificationError as exc:
        assert "tolerance" in str(exc)
    else:
        raise AssertionError("invalid tolerance was accepted")


def test_health_endpoint() -> None:
    response = TestClient(app).get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
