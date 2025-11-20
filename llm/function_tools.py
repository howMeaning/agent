import json
import logging
from typing import Dict, Any, List, Optional

from langchain_community.document_loaders import PyPDFLoader, UnstructuredMarkdownLoader, TextLoader
from langchain_core.tools import tool

from llm.model import OpenAiChatModel
from modules.enums.enums import IssueCategory
from tools.llm_tool import call_llm

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)
load_file_map = {
  "pdf": PyPDFLoader,
  "md": UnstructuredMarkdownLoader,
  "txt": TextLoader,
}

def addIntentHistory(input:str, output:str):
  global _intent_history
  """添加意图历史记录，最多保留50条"""
  # 添加新的意图
  example = """输入：{input}
  结果：{output}
  """.format(input=input, output=output)
  _intent_history.append(example)

  # 如果超过50条，移除最旧的一条
  if len(_intent_history) > 50:
    _intent_history = _intent_history[-50:]

def load_prompt_template(template_dir: str, template_name: str, suffix_name: str) -> str:
  try:
    from pathlib import Path
    file = Path(__file__).resolve()
    #获取到根
    root = file.parent.parent
    for item in root.iterdir():
      if item.is_dir() and item.name == template_dir:
        logger.info(f"找到模板目录:{item}")
        final_name = template_name + "." + suffix_name
        final_path = item.joinpath(final_name)
        logger.info(f"最终模板路径:{final_path}")
        if final_path.exists():
          #如果当前是pdf文档
          data = load_file_map.get(suffix_name)(final_path, encoding="utf-8").load()
          if data is not None:
            return data[0].page_content
  except Exception as e:
    raise e


_intent_history= [

]
#获取小样本 获取50条样本
def get_last_intent() -> Optional[List]:
  global _intent_history
  """获取最近一次的意图"""
  if len(_intent_history) >= 50:
    return _intent_history[-50:]
  else:
    return _intent_history[:]  # 如果不足50条，返回全部

@tool(description="从 Issue JSON 数据中提取标题和描述内容")
def read_issue_content(issue_data: str) -> str:
  """从 Issue 数据中提取标题和描述正文"""
  try:
    loader = load_prompt_template(template_dir="prompt", template_name="github_issue_agent_read_prompt",suffix_name="txt")
    result = call_llm(user_query=issue_data, instruction=loader)
    return result
  except Exception as e:
    logger.error(f"读取 Issue 内容失败: {e}")
    return "无法读取 Issue 内容"

@tool(description="将 Issue 内容分类")
def categorize_issue(text_content: str) -> str:
  """调用 LLM 将 Issue 内容分类"""
  try:
    loader = load_prompt_template(template_dir="prompt", template_name="github_issue_agent_categorize_issue", suffix_name="txt")
    list = get_last_intent()
    if not list:
       list = []
    finally_prompt = loader.format(category=IssueCategory.get_category_dict(), content=text_content, history=list)
    result = call_llm(user_query="text_content", instruction=finally_prompt)

    category = result.strip()

    # 验证分类结果
    valid_categories = ["Bug", "Feature Request", "Question", "Performance", "Security"]
    if category in valid_categories:
      return category
    else:
      # 如果分类不在预期内，使用默认分类
      return "Question"

  except Exception as e:
    logger.error(f"分类 Issue 失败: {e}")
    return "Question"

@tool(description="根据分类结果分配负责的开发者", return_direct=True)
def assign_developer(category: str) -> Dict:
  """根据分类结果分配开发者"""
  try:
    # 使用枚举获取开发者
    developer = IssueCategory.get_developer_by_category(category)
    return {
      "category": category,
      "assign_result": developer
    }
  except Exception as e:
    logger.error(f"分配开发者失败: {e}")
    return {
      "category": category,
      "assign_result": IssueCategory.QUESTION.default_developer
    }

class GitHubIssueTriageAgent:
  def __init__(self):
    # 初始化 LLM
    self.llm = OpenAiChatModel().getModel()
    self.category = {
      "Bug": "程序错误、功能异常、崩溃等问题",
      "Feature Request": "新功能请求、功能改进建议",
      "Question": "使用问题、配置问题、文档疑问"
    }

    # 初始化工具
    self.tools = [
      read_issue_content,
      categorize_issue,
      assign_developer
    ]

  def triage_issue(self, issue_data: json) -> Dict[str, Any]:
    """执行 Issue 分诊"""
    data = json.loads(issue_data)
    try:
      # Agent 执行
      loader = load_prompt_template(template_dir="prompt", template_name="github_issue_agent_triage_prompt", suffix_name="txt")

      final_prompt = loader.format(category=self.category)
      result = call_llm(user_query=f"请对这个 GitHub Issue 进行分诊处理: {issue_data}", instruction=final_prompt, tools=self.tools)
      output = result.get("output")
      logger.info(f"最终返回结果: {output}")
      # 解析结果
      addIntentHistory(input=data.get("body"), output=output)
      return output

    except Exception as e:
      logger.error(f"Issue 分诊失败: {e}")
      return {
        "issue_id": data.get("issue_id"),
        "title": data.get("title"),
        "agent_response": f"分诊失败: {str(e)}",
        "status": "error"
      }


def main():
  """主函数"""

  # 模拟的 Issue 数据
  test_issues = [
    {
      "issue_id": 1,
      "title": "",
      "body": "当在手机浏览器上访问登录页面时，输入框和按钮的布局错乱，无法正常使用。",
      "labels": [],
      "assignee": None,
      "state": "open",
      "created_at": "2024-01-15T10:00:00Z"
    },
    {
      "issue_id": 2,
      "title": "",
      "body": "希望应用能够支持深色模式，这样在夜间使用时不会太刺眼。",
      "labels": [],
      "assignee": None,
      "state": "open",
      "created_at": "2024-01-15T11:30:00Z"
    },
    {
      "issue_id": 3,
      "title": "",
      "body": "在用户量较大的时候，API 的响应时间明显变慢，有时甚至超过 5 秒。",
      "labels": [],
      "assignee": None,
      "state": "open",
      "created_at": "2024-01-15T16:45:00Z"
    }
  ]

  # 创建 Agent
  triage_agent = GitHubIssueTriageAgent()

  # 处理每个 Issue
  for issue in test_issues:
    print(f"\n{'=' * 60}")
    print(f"处理 Issue #{issue['issue_id']}: {issue['title']}")
    print(f"{'=' * 60}")

    result = triage_agent.triage_issue(json.dumps(issue))




if __name__ == "__main__":
  main()