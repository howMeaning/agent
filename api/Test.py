import json
import logging
from typing import Dict, Any, List

from langchain_classic.agents import AgentExecutor, initialize_agent, AgentType
from langchain_core.messages import SystemMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import Tool
from langchain_openai import ChatOpenAI
import os

from llm.model import OpenAiChatModel

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class GitHubIssueTriageAgent:
  def __init__(self):
    # 初始化 LLM
    self.llm = OpenAiChatModel().getModel()

    # 开发者分配映射
    self.developer_mapping = {
      "Bug": "张三",
      "Feature Request": "李四",
      "Question": "王五",
      "Performance": "赵六",
      "Security": "钱七"
    }

    # 初始化工具
    self.tools = self._setup_tools()

    # 创建 Agent
    self.agent = self._create_agent()

  def _setup_tools(self) -> List[Tool]:
    """设置 Agent 的工具"""

    def read_issue_content(issue_data: dict) -> str:
      """从 Issue 数据中提取标题和描述正文"""
      try:
        title = issue_data.get('title', '')
        body = issue_data.get('body', '')
        return f"标题: {title}\n\n描述: {body}"
      except Exception as e:
        logger.error(f"读取 Issue 内容失败: {e}")
        return "无法读取 Issue 内容"

    def categorize_issue(text_content: str) -> str:
      """调用 LLM 将 Issue 内容分类"""
      try:
        prompt = PromptTemplate(
          input_variables=["content"],
          template="""
                    请分析以下 GitHub Issue 内容，并将其分类为以下类别之一：
                    - Bug: 程序错误、功能异常、崩溃等问题
                    - Feature Request: 新功能请求、功能改进建议
                    - Question: 使用问题、配置问题、文档疑问
                    - Performance: 性能问题、响应慢、资源占用高  
                    - Security: 安全问题、漏洞、权限问题

                    Issue 内容:
                    {content}

                    请只返回分类结果（Bug/Feature Request/Question/Performance/Security）：
                    """
        )

        chain = prompt | self.llm
        response = chain.invoke({"content": text_content})
        category = response.content.strip()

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

    def assign_developer(category: str) -> str:
      """根据分类结果分配开发者"""
      try:
        developer = self.developer_mapping.get(category, "王五")  # 默认分配
        return f"建议分配给: {developer}"
      except Exception as e:
        logger.error(f"分配开发者失败: {e}")
        return "建议分配给: 王五"

    def analyze_priority(text_content: str) -> str:
      """分析 Issue 的紧急程度"""
      try:
        prompt = PromptTemplate(
          input_variables=["content"],
          template="""
                    请分析以下 GitHub Issue 的紧急程度：

                    Issue 内容:
                    {content}

                    请根据以下标准判断：
                    - High: 系统崩溃、数据丢失、安全漏洞、核心功能不可用
                    - Medium: 功能异常但不影响核心流程、性能问题
                    - Low: 界面优化、新功能请求、文档问题

                    请只返回优先级（High/Medium/Low）：
                    """
        )

        chain = prompt | self.llm
        response = chain.invoke({"content": text_content})
        return f"优先级: {response.content.strip()}"

      except Exception as e:
        logger.error(f"分析优先级失败: {e}")
        return "优先级: Medium"

    # 创建工具列表
    tools = [
      Tool(
        name="read_issue_content",
        func=read_issue_content,
        description="从 Issue JSON 数据中提取标题和描述内容"
      ),
      Tool(
        name="categorize_issue",
        func=categorize_issue,
        description="将 Issue 内容分类为 Bug/Feature Request/Question/Performance/Security"
      ),
      Tool(
        name="assign_developer",
        func=assign_developer,
        description="根据分类结果分配负责的开发者"
      ),
      Tool(
        name="analyze_priority",
        func=analyze_priority,
        description="分析 Issue 的紧急程度（High/Medium/Low）"
      )
    ]

    return tools

  def _create_agent(self) -> AgentExecutor:
    """创建 Agent 执行器"""

    system_message = SystemMessage(
      content="""你是一个专业的 GitHub Issue 分诊助手。你的任务是：
            1. 读取 Issue 的标题和描述内容
            2. 分析 Issue 的类型（Bug/Feature Request/Question/Performance/Security）
            3. 评估 Issue 的紧急程度
            4. 根据类型分配合适的开发者

            请按照步骤思考，并在每一步使用合适的工具。
            最终输出完整的分诊报告。"""
    )

    agent = initialize_agent(
      tools=self.tools,
      llm=self.llm,
      agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
      verbose=True,
      handle_parsing_errors=True,
      agent_kwargs={
        "system_message": system_message
      }
    )

    return agent

  def triage_issue(self, issue_data: Dict[str, Any]) -> Dict[str, Any]:
    """执行 Issue 分诊"""
    try:
      logger.info(f"开始处理 Issue #{issue_data.get('issue_id', 'Unknown')}")

      # Agent 执行
      result = self.agent.run(
        f"请对这个 GitHub Issue 进行分诊处理: {json.dumps(issue_data, ensure_ascii=False)}"
      )

      # 解析结果
      triage_result = {
        "issue_id": issue_data.get("issue_id"),
        "title": issue_data.get("title"),
        "agent_response": result,
        "status": "success"
      }

      logger.info(f"Issue #{issue_data.get('issue_id')} 分诊完成")
      return triage_result

    except Exception as e:
      logger.error(f"Issue 分诊失败: {e}")
      return {
        "issue_id": issue_data.get("issue_id"),
        "title": issue_data.get("title"),
        "agent_response": f"分诊失败: {str(e)}",
        "status": "error"
      }


def main():
  """主函数"""

  # 模拟的 Issue 数据
  test_issues = [
    {
      "issue_id": 1,
      "title": "登录页面在移动端显示异常",
      "body": "当在手机浏览器上访问登录页面时，输入框和按钮的布局错乱，无法正常使用。",
      "labels": [],
      "assignee": None,
      "state": "open",
      "created_at": "2024-01-15T10:00:00Z"
    },
    {
      "issue_id": 2,
      "title": "建议添加深色模式支持",
      "body": "希望应用能够支持深色模式，这样在夜间使用时不会太刺眼。",
      "labels": [],
      "assignee": None,
      "state": "open",
      "created_at": "2024-01-15T11:30:00Z"
    },
    {
      "issue_id": 3,
      "title": "API 响应时间过慢",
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

    result = triage_agent.triage_issue(issue)

    print(f"\n分诊结果:")
    print(f"- Issue ID: {result['issue_id']}")
    print(f"- 标题: {result['title']}")
    print(f"- 状态: {result['status']}")
    print(f"- Agent 响应:\n{result['agent_response']}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
  main()