"""HTTP API for consent-based face verification."""

from __future__ import annotations

import importlib.util

from fastapi import FastAPI, File, HTTPException, UploadFile

from face_verifier import FaceVerificationError, FaceVerifier


app = FastAPI(title="Face Verification MVP", version="1.0.0")
_face_verifier: FaceVerifier | None = None


def get_verifier() -> FaceVerifier:
    global _face_verifier
    if _face_verifier is None:
        _face_verifier = FaceVerifier()
    return _face_verifier


@app.get("/api/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "provider": "face_recognition",
        "provider_installed": importlib.util.find_spec("face_recognition") is not None,
    }


@app.post("/api/verify")
async def verify(
    reference: UploadFile = File(...),
    probe: UploadFile = File(...),
    tolerance: float = 0.6,
) -> dict[str, object]:
    try:
        result = get_verifier().verify(
            await reference.read(), await probe.read(), tolerance=tolerance
        )
        return result.as_dict()
    except FaceVerificationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
