from fastapi import FastAPI
from app.routes import router
from app.db import init_db
from app.services.logging_service import setup_logging

# Initialize logging before anything else
setup_logging()

app = FastAPI()

# Initialize local database tables before the application starts.
init_db()

# Include the router from app.routes
app.include_router(router, prefix="")

# Root endpoint
@app.get("/")
async def root():
    return {"message": "Hello World"}
