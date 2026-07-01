from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routes import upload, search

app = FastAPI(title="Vector Face Search")

# Allow frontend (running on a different port) to talk to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this later for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload.router, prefix="/api", tags=["upload"])
app.include_router(search.router, prefix="/api", tags=["search"])

@app.get("/")
def root():
    return {"status": "running", "message": "Vector Face Search API"}