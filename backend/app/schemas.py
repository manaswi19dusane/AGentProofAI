from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.db.models import Role


class TicketIn(BaseModel):
    """The request body users send when they want to classify a ticket."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="The customer support ticket text to classify.",
        examples=["I cannot log in to my account after resetting my password."],
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        """Reject empty or whitespace-only ticket text."""
        cleaned_value = value.strip()
        if not cleaned_value:
            raise ValueError("Ticket text must not be empty.")
        return cleaned_value


class TicketOut(BaseModel):
    """The response body our API sends back after making a prediction."""

    id: int
    text: str
    predicted_category: str
    created_at: datetime

    # This allows Pydantic to build the response from a SQLAlchemy Ticket object.
    model_config = ConfigDict(from_attributes=True)


class UserCreate(BaseModel):
    """The request body for creating or logging in a user."""

    email: str = Field(
        ...,
        min_length=3,
        max_length=255,
        description="The user's email address.",
        examples=["agent@example.com"],
    )
    password: str = Field(
        ...,
        min_length=8,
        max_length=128,
        description="The user's password.",
        examples=["strong-password-123"],
    )

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        """Store and compare emails consistently."""
        cleaned_value = value.strip().lower()
        if "@" not in cleaned_value:
            raise ValueError("Enter a valid email address.")
        return cleaned_value


class UserOut(BaseModel):
    """User details returned by auth endpoints."""

    id: int
    email: str

    model_config = ConfigDict(from_attributes=True)


class Token(BaseModel):
    """JWT access token returned after login."""

    access_token: str
    token_type: str


class AccountOut(UserOut):
    role: Role
    is_active: bool
