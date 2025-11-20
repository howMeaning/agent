from typing import Sequence

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage
from pydantic import BaseModel



class MongoDbHistory(BaseChatMessageHistory, BaseModel):
  """
  自定义的mongoDB历史记录
  """
  def add_message(self, message: BaseMessage) -> None:
    super().add_message(message)

  def add_messages(self, messages: Sequence[BaseMessage]) -> None:
    super().add_messages(messages)

  def clear(self) -> None:
    pass






