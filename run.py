"""Launch the 3D Eye Gaze Projection Studio web server."""

import os
import uvicorn

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8085"))
    print(f"Starting GAZE 3D Studio at http://127.0.0.1:{port}")
    uvicorn.run("backend.app:app", host="127.0.0.1", port=port, reload=False)
