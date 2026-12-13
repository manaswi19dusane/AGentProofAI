from uuid import uuid4

from anyio import to_thread
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import authenticate, get_current_user, get_password_hash
from app.db.database import get_db
from app.db.models import Customer, Role, User
from app.db.repository import Repository
from app.schemas import AccountOut, Token, UserCreate, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])
v1 = APIRouter(prefix="/api/v1/auth", tags=["auth"])


@router.post("/register", response_model=UserOut, status_code=201)
async def register_user(user_in: UserCreate, db: AsyncSession = Depends(get_db)):
    hashed = await to_thread.run_sync(get_password_hash, user_in.password)
    try:
        async with db.begin():
            user = User(email=user_in.email, hashed_password=hashed, role=Role.CUSTOMER)
            db.add(user)
            await db.flush()
            db.add(Customer(id=f"CUS-{uuid4().hex}", user_id=user.id))
            Repository(db).audit("register", "success", user.id)
    except IntegrityError as exc:
        raise HTTPException(400, "A user with this email already exists.") from exc
    return user


@router.post("/login", response_model=Token)
@v1.post("/login", response_model=Token)
async def login_user(user_in: UserCreate, db: AsyncSession = Depends(get_db)):
    return {"access_token": await authenticate(Repository(db), user_in.email, user_in.password),
            "token_type": "bearer"}


@v1.get("/me", response_model=AccountOut)
async def me(user: User = Depends(get_current_user)):
    return user
