# Face Verification MVP

A small, consent-based face verification API. It compares a reference image
with a probe image using the `face_recognition` embedding model and returns a
match decision, distance, and threshold used.

## Run locally

```powershell
py -3.11 -m pip install -r requirements.txt
py -3.11 -m uvicorn app:app --reload --port 8002
```

The API is available at `http://127.0.0.1:8002`; interactive documentation is
at `/docs`.

## Verify two images

```powershell
curl.exe -X POST http://127.0.0.1:8002/api/verify `
  -F "reference=@reference.jpg" `
  -F "probe=@probe.jpg" `
  -F "tolerance=0.6"
```

The service requires exactly one detectable face in each image. A lower
tolerance is stricter. The default of `0.6` follows the common
`face_recognition` starting point and should be calibrated on representative
data before use.

## Important limitations

- This is identity verification, not liveness detection; a photograph or
  replayed video may be accepted.
- Do not use it for access control or attendance without explicit consent,
  data-retention rules, secure transport, audit logging, and a human fallback.
- Images are processed in memory and are not persisted by this API.
- The native `dlib` dependency can require a compiler on some platforms.
