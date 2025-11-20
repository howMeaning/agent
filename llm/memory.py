from typing import List, Any

from langchain_classic.memory import ConversationBufferMemory
import logging

from langchain_core.messages import HumanMessage, AIMessage

logging.basicConfig(
  level=logging.INFO,
  format='%(asctime)s - %(message)s',
  datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def create_memory(memroyId: str) -> ConversationBufferMemory:
  """
  创建对话记忆
  :param memory:
  :return:
  """
  try:
    from databases.db_mongoDb import MongoDbConfig
    if not memroyId:
      raise ValueError("memoryId不能为空")
    mongdbConfig = MongoDbConfig()
    mongoDbChatMessageHistory = mongdbConfig.getMongoDbHistoryFromModel(session_id=memroyId)

    if mongoDbChatMessageHistory:
      return ConversationBufferMemory(
        memory_key='history',
        chat_memory=mongoDbChatMessageHistory,
        input_key='question',
        output_key='answer',
        return_messages=True
      )
  except Exception as e:
    logger.error(f"创建MongoDB记忆失败: {str(e)}")
    logger.warning("回退到内存存储")

    # 出错时回退到内存存储
    # 使用ConversationBufferMemory进行内存存储
    return ConversationBufferMemory(
      memory_key="chat_history",
      input_key="question",
      output_key="answer",
      return_messages=True
    )


def format_chat_history(messages: List[Any]) -> str:
  """
  将消息列表格式化为文本

  Args:
      messages: 消息对象列表

  Returns:
      str: 格式化后的对话历史文本
  """
  formatted = ""
  for msg in messages:
    # ininstance用于检查一个对象是否属于指定的类型或类型元组
    # 第一个参数是检查的对象,第二个参数是类型或类型元组
    # 返回 True和False
    if isinstance(msg, HumanMessage):
      formatted += f"用户: {msg.content}\n"
    elif isinstance(msg, AIMessage):
      formatted += f"助手: {msg.content}\n"
  return formatted


if __name__ == '__main__':
  memory = create_memory("test_session")
  memory.save_context({"question": "你好，AI！"}, {"answer": "你好，有什么可以帮您？"})
  memory.save_context({"question": "今天天气怎么样？"}, {"answer": "今天天气晴朗，适合出行。"})

  messages = memory.load_memory_variables({})
  logger.info(f"得到最终的结果：{messages.get("history")}")

  print("[测试] 格式化对话历史：")
  print(format_chat_history(messages.get("history")))
