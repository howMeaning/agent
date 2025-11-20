import logging
from typing import List, Any

from dotenv import load_dotenv
from langchain_classic.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.prompts import ChatPromptTemplate

from llm.model import OpenAiChatModel

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def call_llm(user_query: str, instruction: str, tools: List = [], session_id: str = "") -> Any:
  """
  调用LLM
  :param user_query: 用户的问题
  :param instruction: 上下文指令
  :param last_instruction: 这个表示的是最新的意图
  :return: 大模型的回复
  """
  from llm.memory import create_memory, format_chat_history
  try:

    prompt = ChatPromptTemplate.from_messages(
      [
        (
          "system",
          """
          {instruction}
          
          你必须严格遵守以下格式：
          
          用户输入: {input}
          
          调用工具的参数也必须是：{input}
          
            """,
        ),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
      ]
    )

    if session_id:
      memory = create_memory(memroyId=session_id)
      memorys = memory.load_memory_variables({})
      history = format_chat_history(memorys.get("history"))
      prompt.append({"role": "system", "content": f"对话历史：\n{history}"})

    if tools and len(tools) > 0:
      # 调用工具大模型
      logger.info(f"调用工具大模型，指令：{instruction}，用户输入：{user_query}，工具：{tools}")
      llm = OpenAiChatModel().getModel()
      agent = create_openai_tools_agent(llm, tools, prompt)
      agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

      # 6.测试
      response = agent_executor.invoke({
        "instruction": instruction,
        "input": user_query})
      return response
    else:
      # 如果没有工具，则直接调用大模型
      logger.info(f"调用基本大模型，指令：{instruction}，用户输入：{user_query}")
      llm = OpenAiChatModel().getModel()
      chain = prompt | llm
      response = chain.invoke({"instruction": instruction, "input": user_query})
    logger.info(f"调用大模型，全部返回信息：{response}")
    return response.content

  except Exception as e:
    raise TypeError(f"调用LLM失败，原因：{e}")


if __name__ == '__main__':
  pass



