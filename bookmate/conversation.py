from typing import Literal

from pydantic import BaseModel, Field

MAX_HISTORY_MESSAGES = 6
MAX_MESSAGE_LENGTH = 4000


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_LENGTH, pattern=r"\S")
