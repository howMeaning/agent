import json
import logging
from typing import Dict, Optional, Callable, Type, List

from pydantic import BaseModel

from databases.db_embedding_vector_db import ChromaVector
from llm.function_tools import load_prompt_template
from modules.module import ReviewModel
from tools.llm_tool import call_llm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SmartRestaurantAssistant:
  def __init__(self):
    self.tools = {

    }
  def chat(self, user_query:str)->str or None:

   """
      主要对话函数

      Args:
          user_query: 用户输入的问题

      Returns:
          智能助手的回复
      """
   #创建历史
   chroma = ChromaVector()

   # 向量化用户的输入, 并搜索到相似的文档，找出最相关的几个文本块
   result = chroma.similar_search_items(query=user_query)

   if not result:
     #边界校验
     return "没有找到相关的文档"
   loader = load_prompt_template(template_dir="prompt", template_name="answer_robot_prompt", suffix_name="txt")

   final_loader = loader.format(knowledge_base=result)

   output = call_llm(user_query=user_query, instruction=final_loader)

   return output

def smart_chat(user_query: str):
  """对话聊天的入口"""
  agent = SmartRestaurantAssistant()

  return agent.chat(user_query=user_query, )


def embeded(url: str):
  chromaVector = ChromaVector()
  result = chromaVector.embedded(load_url=url)
  return result


#小样本案例
_intent_history= [
  {
    "用户的输入": "iphone15的摄像头太小了, 如果摄像头再大一点的话拍照就会更加清晰",
    "结果": {
      "sentiment": "negative",
      "product_name": "iphone15",
      "summary": "iphone15的摄像头很小了",
      "mentioned_features": "摄像头"
    }
  }
]


#获取小样本 获取50条样本
def get_last_intent() -> Optional[List]:
  global _intent_history
  """获取最近一次的意图"""
  if len(_intent_history) >= 50:
    return _intent_history[-50:]
  else:
    return _intent_history[:]  # 如果不足50条，返回全部


def extract_structured_data(text_content: str, output_model: Type[BaseModel]) -> BaseModel:
  """
  “非结构化文本到结构化JSON”的提取器
  :param text_content: 信息提取
  :param output_model: 输出的模型
  :return:
  """
  loader = load_prompt_template(template_dir="prompt", template_name="structured_data_prompt", suffix_name="txt")
  error_loader = load_prompt_template(template_dir="prompt", template_name="error_structured_data_prompt", suffix_name="txt")
  if not loader:
    raise ValueError("解析文件失败")
  def handleReviewModelData() -> BaseModel:
    #示例数据也可以从历史当中加载
    examples = get_last_intent()

    schema = dict(output_model.model_json_schema().items())

    reduced_schema = schema
    if "title" in reduced_schema:
      del reduced_schema["title"]
    if "type" in reduced_schema:
      del reduced_schema["type"]

    schema_str = json.dumps(reduced_schema, ensure_ascii=False)

    final_prompt = loader.format(schema=schema_str, text_content=text_content, history=examples)
    response = call_llm(user_query=text_content, instruction=final_prompt)
    try:
      if response.startswith("```json"):
        # llm返回的JSON有时会包含头尾的一些JSON标识
        # 如果有这个JSON的开头的话，则删除前七个字符（保留第七个字符后到结尾）
        response = response[7:]
        # if result.endswith("```"):
        # 如果有这个结尾的话，则删除最后三个字符（保留开头到倒数第三个字符前）
        response = response[:-3]
        # 防止在截取之后末尾有空格的出现
        response = response.strip()
      data_dict = json.loads(response)
      # 创建BaseModel实例
      output = output_model(**data_dict)

      #加入到样本当中
      addIntentHistory(input=text_content, output=response)
      return output
    except json.JSONDecodeError:
      logger.error(f"无法解析LLM返回的JSON: {response}")
      # 默认为直接提问
      raise
    except ValueError as error:
      #进行修复机制
      logger.info(f"进入到修复机制,原因{error}")
      examples = get_last_intent()

      schema = dict(output_model.model_json_schema().items())

      reduced_schema = schema
      if "title" in reduced_schema:
        del reduced_schema["title"]
      if "type" in reduced_schema:
        del reduced_schema["type"]

      schema_str = json.dumps(reduced_schema, ensure_ascii=False)

      final_prompt = error_loader.format(schema=schema_str, text_content=text_content, history=examples, error_info=error)
      response = call_llm(user_query=text_content, instruction=final_prompt)
      try:
        if response.startswith("```json"):
          # llm返回的JSON有时会包含头尾的一些JSON标识
          # 如果有这个JSON的开头的话，则删除前七个字符（保留第七个字符后到结尾）
          response = response[7:]
          # if result.endswith("```"):
          # 如果有这个结尾的话，则删除最后三个字符（保留开头到倒数第三个字符前）
          response = response[:-3]
          # 防止在截取之后末尾有空格的出现
          response = response.strip()
        data_dict = json.loads(response)
        # 创建BaseModel实例
        output = output_model(**data_dict)

        # 加入到样本当中
        addIntentHistory(input=text_content, output=response)
        return output
      except json.JSONDecodeError:
        logger.error(f"无法解析LLM返回的JSON: {response}")
        # 默认为直接提问
        raise



  #动态指定使用某一个函数进行处理，也可以加入客户邮件、会议纪要
  mode_mapping:Dict[Type[BaseModel], Callable[[], BaseModel]] = { ReviewModel: handleReviewModelData,}

  if output_model in mode_mapping:
    return mode_mapping.get(output_model)()


def addIntentHistory(input:str, output:str):
  global _intent_history
  """添加意图历史记录，最多保留50条"""
  # 添加新的意图
  example = """用户的输入：{input}
  结果：{output}
  """.format(input=input, output=output)
  _intent_history.append(example)

  # 如果超过50条，移除最旧的一条
  if len(_intent_history) > 50:
    _intent_history = _intent_history[-50:]


if __name__ == '__main__':
  # smartChat = SmartRestaurantAssistant()
  # print(smartChat.chat(user_query="什么是回表"))
  print(extract_structured_data(text_content="iphone15苹果手机的摄像头不是很好", output_model= ReviewModel))
