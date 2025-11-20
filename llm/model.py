import os
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from langchain_community.chat_models import ChatOllama
from langchain_openai import ChatOpenAI, OpenAI, OpenAIEmbeddings

load_dotenv()

@dataclass
class OpenAiChatModel:
  chatModel: str = os.getenv("OPENAI_MODEL_NAME")
  temperature  = os.getenv("OPENAI_CHAT_TEMPERATURE")
  embeddingModel: str = os.getenv("OPENAI_CHAT_EMBEDDING_MODEL")

  def getModel(self) -> Any:
    return ChatOpenAI(
      base_url="https://api.openai-proxy.org/v1",
      model=self.chatModel,
      temperature=self.temperature
  )

  def getEmbeddings(self)->OpenAIEmbeddings:
    return OpenAIEmbeddings(
      base_url="https://api.openai-proxy.org/v1",
      model=self.embeddingModel,
    )



if __name__ == "__main__":
  # openAi = OpenAiChatModel().getModel()
  # content = openAi.invoke("你是谁").content
  # print(content)

  resp = OpenAiChatModel().getEmbeddings().embed_query("你是谁")
  print(len(resp))

