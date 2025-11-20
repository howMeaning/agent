import logging
from typing import Optional, List

from fastapi import FastAPI
from pydantic import BaseModel

from services.service import smart_chat, embeded

logging.basicConfig(
  level=logging.INFO,
  format='%(asctime)s - %(message)s',
  datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
  """智能对话请求"""
  query: str  # 输入的自然语言：我想查询川菜系列


class ChatResponse(BaseModel):
  """智能对话响应"""
  success: bool  # 成功失败表示
  query: str=None  # 原始查询内容
  response: Optional[str] = None  # 响应内容（如果是询问的是普通问题或者配送问题 response中就有模型的回复内容 recommendation没有数据）
  recommendation: Optional[str] = None  # （如果是询问菜品推荐相关的问题 recommendation 就有模型推荐的内容 response中就有模型的回复内容 response）
  menu_ids: Optional[
    List[str]] = None  # （如果是询问菜品推荐相关的问题 recommendation、menu_ids 都有模型推荐的内容（模型生成的推荐语言 推荐的菜品id列表）  response中就有模型的回复内容）


app = FastAPI(
  debug=True,
  title="AiMenu智能点餐系统",
  description="欢迎来到智慧点餐系统",
  version="1.0.0",
)


@app.get("/")
async def root():
  return {"Hello": "World"}


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
  """
    智能对话接口

    接收用户问题，返回智能助手回复
    """
  # 1.调用聊天方法
  chat_response = smart_chat(user_query=request.query)  #  str  or  dict

  logger.info(f"得到结果：{chat_response}")

  # 2.根据回复的内容，判断是推荐菜品的回复还是普通问题询问以及菜品推荐问题的询问 封装对应的ChatResponse对象
  if isinstance(chat_response, dict) and "recommendation" in chat_response and "menu_ids" in chat_response:
    return ChatResponse(
      success=True,
      query=request.query,
      recommendation=chat_response.get("recommendation"),
      menu_ids=chat_response.get("menu_ids")
    )
  else:
    return ChatResponse(
      success=True,
      query=request.query,
      response=chat_response
    )

@app.post("/embedded")
def embedded(url: str):
  """
    智能对话接口

    接收用户问题，返回智能助手回复
    """
  result = embeded(url=url)
  # 1.调用聊天方法
  return ChatResponse(
    success=True,
    response="success" if result else "error"
  )
