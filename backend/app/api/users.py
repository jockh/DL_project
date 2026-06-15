from fastapi import APIRouter

router = APIRouter()

@router.get("/")
def uploads_test():
    return {"message": "uploads router ok"}