"""Consent-oriented face verification service."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any, Protocol


class FaceVerificationError(ValueError):
    """A request cannot be verified safely."""


class FaceBackend(Protocol):
    def encode(self, image_bytes: bytes) -> Any: ...
    def distance(self, reference: Any, probe: Any) -> float: ...


class FaceRecognitionBackend:
    """Adapter around the optional face_recognition package."""

    def __init__(self) -> None:
        try:
            import face_recognition
        except ImportError as exc:
            raise RuntimeError(
                "face_recognition is not installed; install requirements.txt"
            ) from exc
        self._library = face_recognition

    def encode(self, image_bytes: bytes) -> Any:
        image = self._library.load_image_file(io.BytesIO(image_bytes))
        locations = self._library.face_locations(image)
        if len(locations) != 1:
            raise FaceVerificationError(
                f"Expected exactly one face, found {len(locations)}"
            )
        encodings = self._library.face_encodings(image, known_face_locations=locations)
        if len(encodings) != 1:
            raise FaceVerificationError("Could not encode the detected face")
        return encodings[0]

    def distance(self, reference: Any, probe: Any) -> float:
        return float(self._library.face_distance([reference], probe)[0])


@dataclass(frozen=True)
class VerificationResult:
    matched: bool
    distance: float
    tolerance: float

    def as_dict(self) -> dict[str, object]:
        return {
            "verified": self.matched,
            "distance": round(self.distance, 6),
            "tolerance": self.tolerance,
        }


class FaceVerifier:
    """Validate inputs and compare two face embeddings."""

    MAX_IMAGE_BYTES = 10 * 1024 * 1024

    def __init__(self, backend: FaceBackend | None = None) -> None:
        self.backend = backend or FaceRecognitionBackend()

    def verify(
        self, reference_bytes: bytes, probe_bytes: bytes, tolerance: float = 0.6
    ) -> VerificationResult:
        if not 0 < tolerance <= 1:
            raise FaceVerificationError("tolerance must be greater than 0 and at most 1")
        for name, payload in (("reference", reference_bytes), ("probe", probe_bytes)):
            if not payload:
                raise FaceVerificationError(f"{name} image is empty")
            if len(payload) > self.MAX_IMAGE_BYTES:
                raise FaceVerificationError(f"{name} image exceeds the 10 MB limit")

        reference = self.backend.encode(reference_bytes)
        probe = self.backend.encode(probe_bytes)
        distance = self.backend.distance(reference, probe)
        return VerificationResult(
            matched=distance <= tolerance,
            distance=distance,
            tolerance=tolerance,
        )
