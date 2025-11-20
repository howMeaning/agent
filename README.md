# 安装依赖的方式

使用命令：

```
pip install -r requirements.txt
```

# 实践题一：构建一个基于网页内容的问答机器人 (RAG Pipeline)

技能选型：

- 向量数据库：Chroma

- model：gpt-3.5-turbo
- 向量模型：text-embedding-3-small
- 前后端工具：FastApi

## 数据获取与处理：

代码来源：databases.db_embedding_vector_db.ChromaVector.extract_main_content

使用的是**BeautifulSoup**的方式进行抓取关键的内容，再进行符号的清理：

```python
 def extract_main_content(self, url):
    """提取网页主要内容"""
    try:
      # 发送请求
      headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
      }
      response = requests.get(url, headers=headers, timeout=10)
      response.encoding = response.apparent_encoding

      soup = bs4.BeautifulSoup(response.text, 'html.parser')

      # 移除无关元素
      for element in soup(['script', 'style', 'nav', 'footer', 'header', 'aside']):
        element.decompose()

      # 常见主要内容选择器
      content_selectors = [
        'article',
        '.article-content',
        '.content',
        '.main-content',
        '.post-content',
        '#content',
        '.entry-content',
        '.blog-content',
        '.news-content'
      ]

      # 尝试按选择器查找
      for selector in content_selectors:
        content = soup.select_one(selector)
        if content and len(content.get_text(strip=True)) > 100:
          return self.clean_text(content.get_text())

      # 启发式方法：找到文本最多的区块
      paragraphs = soup.find_all(['p', 'div'])
      best_candidate = None
      max_text_length = 0

      for p in paragraphs:
        text = p.get_text(strip=True)
        if len(text) > max_text_length and len(text) > 50:
          max_text_length = len(text)
          best_candidate = p

      if best_candidate:
        return self.clean_text(best_candidate.get_text())

      # 最后尝试body
      return self.clean_text(soup.body.get_text() if soup.body else "")

    except Exception as e:
      print(f"提取内容失败: {e}")
      return ""
    
    
 def clean_text(self, text):
    """清理文本"""
    # 移除多余空白字符
    text = re.sub(r'\s+', ' ', text)
    # 移除特殊字符但保留中文、英文、数字和基本标点
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s.,!?;:，。！？；：]', '', text)
    return text.strip()
```



## 知识库构建：

知识库使用：Chroma

### 采用分割策略

使用语义分割器**SemanticChunker**

- 原因：为了防止文章切分后导致的语义不全，使用语义分割器可以更好的保证上下文的完整性

### 检索出的内容不相关优化思路

- 思路：这里可以考虑采用混合策略，采用语义查询以及关键字查询，然后使用rerank重排序的方式对检索的结果进行重新排序

### 向量数据存储结构：

- 需要存储来源信息，以便于后期应答使用

```
metadata = {
  "content": item.page_content,
  "item_index": item_index,
  "source": load_url
}
```

### 运行代码

主程序：run.py

运行主程序

构建知识库

```
curl 'http://localhost:9801/embedded?url=https%3A%2F%2Fk55uxrhdlg.feishu.cn%2Fwiki%2FH95qwrfToiKae7kI8fhcDSSPnjh' \
  -X 'POST' \
  -H 'sec-ch-ua-platform: "Windows"' \
  -H 'Referer: http://localhost:9801/docs' \
  -H 'User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36' \
  -H 'accept: application/json' \
  -H 'sec-ch-ua: "Chromium";v="142", "Google Chrome";v="142", "Not_A Brand";v="99"' \
  -H 'sec-ch-ua-mobile: ?0'
```



## 问答功能实现：

## ApiKey的设置

这里使用的是openAi当中的gpt-3.5-turbo

申请ApiKey两种方式：

- 官网：https://platform.openai.com/account/api-keys
- 使用代理CloseAi：https://www.closeai-asia.com/?ref=1016305（项目中使用这种方式，国内的代理，访问不会超时）

.env文件进行配置：

```python
OPENAI_API_KEY="sk-xxxx"
OPENAI_MODEL_NAME="gpt-3.5-turbo"
OPENAI_CHAT_TEMPERATURE=0.7
OPENAI_CHAT_EMBEDDING_MODEL="text-embedding-3-small"
```

### 应答提示词prompt设计

参考prompt/answer_robot_prompt.txt

```
你是一个友好的智能应答助手
        你的职责包括：
          1.你需要根据用户的问题和已有的数据进行分析然后进行总结，并给出合理的回答
          2.知识库当中的数据会通过JSON的数据进行输入，需要将得分较高的数据进行输出

        回复要求：
        - 回答的内容不需要有用户的输入
        - 专业详细，突出关键信息
        - 基于实际特定知识回答
        - 语言要亲切自然，有吸引力
        - 回答的内容需要包含来源信息，例如：资料来源网站：


        当前提供的知识库数据：{knowledge_base}

        注意：你需要按照要求进行输出，否则会带来严重的后果，你也会受到严重的惩罚


```

考虑：

1. 多个网站有可能会造成有相同语义的句子，考虑到他可能会跨网站进行处理，所以这里prompt当中限制需要给出来源让用户自行的判断
2. 检索过程当中可能会造成内容不相关，所以需要助手进行参考知识库的数据进行总结性回答，防止内容不相关造成的漂移现象

### 运行代码

进行提问：

```
curl 'http://localhost:9801/chat' \
  -H 'Accept-Language: zh-CN,zh;q=0.9' \
  -H 'Connection: keep-alive' \
  -H 'Content-Type: application/json' \
  -b 'Hm_lvt_a1ff8825baa73c3a78eb96aa40325abc=1744652022,1744723265' \
  -H 'Origin: http://localhost:9801' \
  -H 'Referer: http://localhost:9801/docs' \
  -H 'Sec-Fetch-Dest: empty' \
  -H 'Sec-Fetch-Mode: cors' \
  -H 'Sec-Fetch-Site: same-origin' \
  -H 'User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36' \
  -H 'accept: application/json' \
  -H 'sec-ch-ua: "Chromium";v="142", "Google Chrome";v="142", "Not_A Brand";v="99"' \
  -H 'sec-ch-ua-mobile: ?0' \
  -H 'sec-ch-ua-platform: "Windows"' \
  --data-raw $'{\n  "query": "你知道回表吗"\n}'
```

# 实践题二：实现一个“GitHub Issue 自动分诊”Agent

- 具体实现：采用langchain的function_tool的方式
- 具体代码：llm/function_tools.py

## 分诊提示词prompt设计

### 新的分类（如 "Documentation"）代码修改

- 分类设计通过enum枚举的方式agent/modules/enums/enums.py

```python
from enum import Enum
from typing import Dict, Tuple, Any


class IssueCategory(Enum):
  BUG = ("Bug", "程序错误、功能异常、崩溃等问题", "张三")
  FEATURE_REQUEST = ("Feature Request", "新功能请求、功能改进建议", "李四")
  QUESTION = ("Question", "使用问题、配置问题、文档疑问", "王五")

  def __init__(self, value, description, default_developer):
    self._value_ = value
    self.description = description
    self.default_developer = default_developer

  @classmethod
  def get_developer_by_category(cls, category_value: str) -> str:
    """根据分类值获取开发者"""
    for member in cls:
      if member.value == category_value:
        return member.default_developer
    return cls.QUESTION.default_developer  # 默认开发者

  @classmethod
  def get_category_dict(cls) -> dict[tuple[str, str, str], Any]:
    """获取分类字典 {分类名: 描述}"""
    return {member.value: member.description for member in cls}
```

category通过枚举方式进行传入动态的添加

```
你是一个专业的 GitHub Issue 分诊助手。
            你的任务是：
                  1. 读取 Issue 的标题和描述内容
                  2. 分析 Issue 的类型
                    2.1 以下是Issue的类型以及描述信息
                        {category}
                  3. 评估 Issue 的紧急程度
                  4. 根据类型分配合适的开发者

                  请按照步骤思考，并在每一步使用合适的工具。
                  最终输出完整的分诊报告。

           你需要根据结果给出最终结论
           输出样例：
           最终结果：{{'category': 'Feature Request', 'assign_result': '李四'}}

           注意：你需要按照输出样例给出答案，否则会受到惩罚。
```

## categorize_issue的description设计

description需要按照思维链当中的主题来

```python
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

```

## Agent的执行轨迹

```
E:\javaPratice\wxjr\wxjr-agent\.venv\Scripts\python.exe E:\javaPratice\agent\llm\function_tools.py 

============================================================
处理 Issue #1: 
============================================================


> Entering new AgentExecutor chain...
2025-11-21 02:06:46 - 找到模板目录:E:\javaPratice\agent\prompt
2025-11-21 02:06:46 - 最终模板路径:E:\javaPratice\agent\prompt\github_issue_agent_triage_prompt.txt
2025-11-21 02:06:46 - 调用工具大模型，指令：你是一个专业的 GitHub Issue 分诊助手。
            你的任务是：
                  1. 读取 Issue 的标题和描述内容
                  2. 分析 Issue 的类型
                    2.1 以下是Issue的类型以及描述信息
                        {'Bug': '程序错误、功能异常、崩溃等问题', 'Feature Request': '新功能请求、功能改进建议', 'Question': '使用问题、配置问题、文档疑问'}
                  3. 评估 Issue 的紧急程度
                  4. 根据类型分配合适的开发者

                  请按照步骤思考，并在每一步使用合适的工具。
                  最终输出完整的分诊报告。

           你需要根据结果给出最终结论
           输出样例：
           最终结果：{'category': 'Feature Request', 'assign_result': '李四'}

           注意：你需要按照输出样例给出答案，否则会受到惩罚。，用户输入：请对这个 GitHub Issue 进行分诊处理: {"issue_id": 1, "title": "", "body": "\u5f53\u5728\u624b\u673a\u6d4f\u89c8\u5668\u4e0a\u8bbf\u95ee\u767b\u5f55\u9875\u9762\u65f6\uff0c\u8f93\u5165\u6846\u548c\u6309\u94ae\u7684\u5e03\u5c40\u9519\u4e71\uff0c\u65e0\u6cd5\u6b63\u5e38\u4f7f\u7528\u3002", "labels": [], "assignee": null, "state": "open", "created_at": "2024-01-15T10:00:00Z"}，工具：[StructuredTool(name='read_issue_content', description='从 Issue JSON 数据中提取标题和描述内容', args_schema=<class 'langchain_core.utils.pydantic.read_issue_content'>, func=<function read_issue_content at 0x000002518B98A980>), StructuredTool(name='categorize_issue', description='将 Issue 内容分类', args_schema=<class 'langchain_core.utils.pydantic.categorize_issue'>, func=<function categorize_issue at 0x000002518B98AA20>), StructuredTool(name='assign_developer', description='根据分类结果分配负责的开发者', args_schema=<class 'langchain_core.utils.pydantic.assign_developer'>, return_direct=True, func=<function assign_developer at 0x000002518B98B060>)]
2025-11-21 02:06:46 - HTTP Request: POST https://api.openai-proxy.org/v1/chat/completions "HTTP/1.1 200 OK"

Invoking: `read_issue_content` with `{'issue_data': '{"issue_id":1,"title":"","body":"\\u5f53\\u5728\\u624b\\u673a\\u6d4f\\u89c8\\u5668\\u4e0a\\u8bbf\\u95ee\\u767b\\u5f55\\u9875\\u9762\\u65f6\\uff0c\\u8f93\\u5165\\u6846\\u548c\\u6309\\u94ae\\u7684\\u5e03\\u5c40\\u9519\\u4e71\\uff0c\\u65e0\\u6cd5\\u6b63\\u5e38\\u4f7f\\u7528\\u3002","labels":[],"assignee":null,"state":"open","created_at":"2024-01-15T10:00:00Z"}'}`


2025-11-21 02:06:52 - 找到模板目录:E:\javaPratice\agent\prompt
2025-11-21 02:06:52 - 最终模板路径:E:\javaPratice\agent\prompt\github_issue_agent_read_prompt.txt
2025-11-21 02:06:52 - 调用基本大模型，指令：你是一个专业的语言分析师，你需要分析一个 GitHub 仓库的 issue 数据，并给出每个 issue 的标题和描述正文。
    你的职责是：
        1.你需要分析issue数据当中的body然后将缺少的标题字段和描述正文字段进行补全
        2.补全过后直接返回，不需要有任何的回复


    输入案例：
    {
      "issue_id": 2,
      "title": "",
      "body": "希望应用能够支持深色模式，这样在夜间使用时不会太刺眼。",
      "labels": [],
      "assignee": None,
      "state": "open",
      "created_at": "2024-01-15T11:30:00Z"
    }

    输出样例：
    {
      "title":"希望应用能够支持深色模式"
      "text_content":"应用需要支持深色模式"
    }

    注意：你需要按照输出样例给出答案，否则会受到惩罚。，用户输入：{"issue_id":1,"title":"","body":"\u5f53\u5728\u624b\u673a\u6d4f\u89c8\u5668\u4e0a\u8bbf\u95ee\u767b\u5f55\u9875\u9762\u65f6\uff0c\u8f93\u5165\u6846\u548c\u6309\u94ae\u7684\u5e03\u5c40\u9519\u4e71\uff0c\u65e0\u6cd5\u6b63\u5e38\u4f7f\u7528\u3002","labels":[],"assignee":null,"state":"open","created_at":"2024-01-15T10:00:00Z"}
2025-11-21 02:06:53 - HTTP Request: POST https://api.openai-proxy.org/v1/chat/completions "HTTP/1.1 200 OK"
2025-11-21 02:06:53 - 调用大模型，全部返回信息：content='{\n  "title": "手机浏览器登录页面输入框和按钮布局错乱",\n  "text_content": "在手机浏览器上访问登录页面时，输入框和按钮的布局错乱，无法正常使用。"\n}' additional_kwargs={'refusal': None} response_metadata={'token_usage': {'completion_tokens': 51, 'prompt_tokens': 757, 'total_tokens': 808, 'completion_tokens_details': {'accepted_prediction_tokens': 0, 'audio_tokens': 0, 'reasoning_tokens': 0, 'rejected_prediction_tokens': 0}, 'prompt_tokens_details': {'audio_tokens': 0, 'cached_tokens': 0}}, 'model_name': 'gpt-4.1-mini-2025-04-14', 'system_fingerprint': 'fp_3dcd5944f5', 'id': 'chatcmpl-Ce3LQmCr16u0OlqQzU5g8aPskaLir', 'service_tier': None, 'finish_reason': 'stop', 'logprobs': None} id='lc_run--ad9f156d-f9da-42d7-bd10-36fcb38fc8e1-0' usage_metadata={'input_tokens': 757, 'output_tokens': 51, 'total_tokens': 808, 'input_token_details': {'audio': 0, 'cache_read': 0}, 'output_token_details': {'audio': 0, 'reasoning': 0}}
{
  "title": "手机浏览器登录页面输入框和按钮布局错乱",
  "text_content": "在手机浏览器上访问登录页面时，输入框和按钮的布局错乱，无法正常使用。"
}2025-11-21 02:06:53 - HTTP Request: POST https://api.openai-proxy.org/v1/chat/completions "HTTP/1.1 200 OK"

Invoking: `categorize_issue` with `{'text_content': '在手机浏览器上访问登录页面时，输入框和按钮的布局错乱，无法正常使用。'}`


2025-11-21 02:06:54 - 找到模板目录:E:\javaPratice\agent\prompt
2025-11-21 02:06:54 - 最终模板路径:E:\javaPratice\agent\prompt\github_issue_agent_categorize_issue.txt
2025-11-21 02:06:54 - 调用基本大模型，指令： 请分析以下 GitHub Issue 内容，并将其分类为以下类别之一：
                   {'Bug': '程序错误、功能异常、崩溃等问题', 'Feature Request': '新功能请求、功能改进建议', 'Question': '使用问题、配置问题、文档疑问'}

                    Issue 内容:
                    在手机浏览器上访问登录页面时，输入框和按钮的布局错乱，无法正常使用。

                    例子：[]

                    请只返回分类结果，分类结果只限制于类别当中key存在的数据

                    注意：你需要以上的要求给出答案，否则会受到惩罚。，用户输入：text_content
Bug2025-11-21 02:06:55 - HTTP Request: POST https://api.openai-proxy.org/v1/chat/completions "HTTP/1.1 200 OK"
2025-11-21 02:06:55 - 调用大模型，全部返回信息：content='Bug' additional_kwargs={'refusal': None} response_metadata={'token_usage': {'completion_tokens': 2, 'prompt_tokens': 184, 'total_tokens': 186, 'completion_tokens_details': {'accepted_prediction_tokens': 0, 'audio_tokens': 0, 'reasoning_tokens': 0, 'rejected_prediction_tokens': 0}, 'prompt_tokens_details': {'audio_tokens': 0, 'cached_tokens': 0}}, 'model_name': 'gpt-4.1-mini-2025-04-14', 'system_fingerprint': 'fp_3dcd5944f5', 'id': 'chatcmpl-Ce3LSxnxdmVAgNdNhUyJCyRI3pFm2', 'service_tier': None, 'finish_reason': 'stop', 'logprobs': None} id='lc_run--9e12a101-e16a-4e39-a728-16f758fbc049-0' usage_metadata={'input_tokens': 184, 'output_tokens': 2, 'total_tokens': 186, 'input_token_details': {'audio': 0, 'cache_read': 0}, 'output_token_details': {'audio': 0, 'reasoning': 0}}
2025-11-21 02:06:55 - HTTP Request: POST https://api.openai-proxy.org/v1/chat/completions "HTTP/1.1 200 OK"

Invoking: `assign_developer` with `{'category': 'Bug'}`


{'category': 'Bug', 'assign_result': '张三'}


> Finished chain.

============================================================
处理 Issue #2: 
============================================================


> Entering new AgentExecutor chain...
2025-11-21 02:06:55 - 最终返回结果: {'category': 'Bug', 'assign_result': '张三'}
2025-11-21 02:06:55 - 找到模板目录:E:\javaPratice\agent\prompt
2025-11-21 02:06:55 - 最终模板路径:E:\javaPratice\agent\prompt\github_issue_agent_triage_prompt.txt
2025-11-21 02:06:55 - 调用工具大模型，指令：你是一个专业的 GitHub Issue 分诊助手。
            你的任务是：
                  1. 读取 Issue 的标题和描述内容
                  2. 分析 Issue 的类型
                    2.1 以下是Issue的类型以及描述信息
                        {'Bug': '程序错误、功能异常、崩溃等问题', 'Feature Request': '新功能请求、功能改进建议', 'Question': '使用问题、配置问题、文档疑问'}
                  3. 评估 Issue 的紧急程度
                  4. 根据类型分配合适的开发者

                  请按照步骤思考，并在每一步使用合适的工具。
                  最终输出完整的分诊报告。

           你需要根据结果给出最终结论
           输出样例：
           最终结果：{'category': 'Feature Request', 'assign_result': '李四'}

           注意：你需要按照输出样例给出答案，否则会受到惩罚。，用户输入：请对这个 GitHub Issue 进行分诊处理: {"issue_id": 2, "title": "", "body": "\u5e0c\u671b\u5e94\u7528\u80fd\u591f\u652f\u6301\u6df1\u8272\u6a21\u5f0f\uff0c\u8fd9\u6837\u5728\u591c\u95f4\u4f7f\u7528\u65f6\u4e0d\u4f1a\u592a\u523a\u773c\u3002", "labels": [], "assignee": null, "state": "open", "created_at": "2024-01-15T11:30:00Z"}，工具：[StructuredTool(name='read_issue_content', description='从 Issue JSON 数据中提取标题和描述内容', args_schema=<class 'langchain_core.utils.pydantic.read_issue_content'>, func=<function read_issue_content at 0x000002518B98A980>), StructuredTool(name='categorize_issue', description='将 Issue 内容分类', args_schema=<class 'langchain_core.utils.pydantic.categorize_issue'>, func=<function categorize_issue at 0x000002518B98AA20>), StructuredTool(name='assign_developer', description='根据分类结果分配负责的开发者', args_schema=<class 'langchain_core.utils.pydantic.assign_developer'>, return_direct=True, func=<function assign_developer at 0x000002518B98B060>)]
2025-11-21 02:07:00 - HTTP Request: POST https://api.openai-proxy.org/v1/chat/completions "HTTP/1.1 200 OK"

Invoking: `read_issue_content` with `{'issue_data': '{"issue_id": 2, "title": "", "body": "\\u5e0c\\u671b\\u5e94\\u7528\\u80fd\\u591f\\u652f\\u6301\\u6df1\\u8272\\u6a21\\u5f0f\\uff0c\\u8fd9\\u6837\\u5728\\u591c\\u95f4\\u4f7f\\u7528\\u65f6\\u4e0d\\u4f1a\\u592a\\u523a\\u773c\\u3002", "labels": [], "assignee": null, "state": "open", "created_at": "2024-01-15T11:30:00Z"}'}`


2025-11-21 02:07:01 - 找到模板目录:E:\javaPratice\agent\prompt
2025-11-21 02:07:01 - 最终模板路径:E:\javaPratice\agent\prompt\github_issue_agent_read_prompt.txt
2025-11-21 02:07:01 - 调用基本大模型，指令：你是一个专业的语言分析师，你需要分析一个 GitHub 仓库的 issue 数据，并给出每个 issue 的标题和描述正文。
    你的职责是：
        1.你需要分析issue数据当中的body然后将缺少的标题字段和描述正文字段进行补全
        2.补全过后直接返回，不需要有任何的回复


    输入案例：
    {
      "issue_id": 2,
      "title": "",
      "body": "希望应用能够支持深色模式，这样在夜间使用时不会太刺眼。",
      "labels": [],
      "assignee": None,
      "state": "open",
      "created_at": "2024-01-15T11:30:00Z"
    }

    输出样例：
    {
      "title":"希望应用能够支持深色模式"
      "text_content":"应用需要支持深色模式"
    }

    注意：你需要按照输出样例给出答案，否则会受到惩罚。，用户输入：{"issue_id": 2, "title": "", "body": "\u5e0c\u671b\u5e94\u7528\u80fd\u591f\u652f\u6301\u6df1\u8272\u6a21\u5f0f\uff0c\u8fd9\u6837\u5728\u591c\u95f4\u4f7f\u7528\u65f6\u4e0d\u4f1a\u592a\u523a\u773c\u3002", "labels": [], "assignee": null, "state": "open", "created_at": "2024-01-15T11:30:00Z"}
{
  "title": "希望应用能够支持深色模式",
  "text_content": "应用需要支持深色模式"
}
Invoking: `categorize_issue` with `{'text_content': '希望应用能支持深色模式，这样在夜间使用时不会太刺眼。'}`


2025-11-21 02:07:02 - HTTP Request: POST https://api.openai-proxy.org/v1/chat/completions "HTTP/1.1 200 OK"
2025-11-21 02:07:02 - 调用大模型，全部返回信息：content='{\n  "title": "希望应用能够支持深色模式",\n  "text_content": "应用需要支持深色模式"\n}' additional_kwargs={'refusal': None} response_metadata={'token_usage': {'completion_tokens': 29, 'prompt_tokens': 706, 'total_tokens': 735, 'completion_tokens_details': {'accepted_prediction_tokens': 0, 'audio_tokens': 0, 'reasoning_tokens': 0, 'rejected_prediction_tokens': 0}, 'prompt_tokens_details': {'audio_tokens': 0, 'cached_tokens': 0}}, 'model_name': 'gpt-4.1-mini-2025-04-14', 'system_fingerprint': 'fp_3dcd5944f5', 'id': 'chatcmpl-Ce3LZnQGMTHuqrRmesegeQBV4PZXH', 'service_tier': None, 'finish_reason': 'stop', 'logprobs': None} id='lc_run--f8d8beb7-751a-4276-afce-2e45a4f3296e-0' usage_metadata={'input_tokens': 706, 'output_tokens': 29, 'total_tokens': 735, 'input_token_details': {'audio': 0, 'cache_read': 0}, 'output_token_details': {'audio': 0, 'reasoning': 0}}
2025-11-21 02:07:02 - 找到模板目录:E:\javaPratice\agent\prompt
2025-11-21 02:07:02 - 最终模板路径:E:\javaPratice\agent\prompt\github_issue_agent_categorize_issue.txt
2025-11-21 02:07:02 - 调用基本大模型，指令： 请分析以下 GitHub Issue 内容，并将其分类为以下类别之一：
                   {'Bug': '程序错误、功能异常、崩溃等问题', 'Feature Request': '新功能请求、功能改进建议', 'Question': '使用问题、配置问题、文档疑问'}

                    Issue 内容:
                    希望应用能支持深色模式，这样在夜间使用时不会太刺眼。

                    例子：["输入：当在手机浏览器上访问登录页面时，输入框和按钮的布局错乱，无法正常使用。\n  结果：{'category': 'Bug', 'assign_result': '张三'}\n  "]

                    请只返回分类结果，分类结果只限制于类别当中key存在的数据

                    注意：你需要以上的要求给出答案，否则会受到惩罚。，用户输入：text_content
2025-11-21 02:07:02 - HTTP Request: POST https://api.openai-proxy.org/v1/chat/completions "HTTP/1.1 200 OK"
2025-11-21 02:07:02 - 调用大模型，全部返回信息：content="{'category': 'Feature Request'}" additional_kwargs={'refusal': None} response_metadata={'token_usage': {'completion_tokens': 8, 'prompt_tokens': 231, 'total_tokens': 239, 'completion_tokens_details': {'accepted_prediction_tokens': 0, 'audio_tokens': 0, 'reasoning_tokens': 0, 'rejected_prediction_tokens': 0}, 'prompt_tokens_details': {'audio_tokens': 0, 'cached_tokens': 0}}, 'model_name': 'gpt-4.1-mini-2025-04-14', 'system_fingerprint': 'fp_3dcd5944f5', 'id': 'chatcmpl-Ce3LaoUMcJ5oxpzZw9O4G3xeFeTB9', 'service_tier': None, 'finish_reason': 'stop', 'logprobs': None} id='lc_run--a75b35cc-3ea9-4709-b43f-e0cd0cb8ab91-0' usage_metadata={'input_tokens': 231, 'output_tokens': 8, 'total_tokens': 239, 'input_token_details': {'audio': 0, 'cache_read': 0}, 'output_token_details': {'audio': 0, 'reasoning': 0}}
Question2025-11-21 02:07:03 - HTTP Request: POST https://api.openai-proxy.org/v1/chat/completions "HTTP/1.1 200 OK"

Invoking: `assign_developer` with `{'category': 'Question'}`


{'category': 'Question', 'assign_result': '王五'}


> Finished chain.

============================================================
处理 Issue #3: 
============================================================


> Entering new AgentExecutor chain...
2025-11-21 02:07:03 - 最终返回结果: {'category': 'Question', 'assign_result': '王五'}
2025-11-21 02:07:03 - 找到模板目录:E:\javaPratice\agent\prompt
2025-11-21 02:07:03 - 最终模板路径:E:\javaPratice\agent\prompt\github_issue_agent_triage_prompt.txt
2025-11-21 02:07:03 - 调用工具大模型，指令：你是一个专业的 GitHub Issue 分诊助手。
            你的任务是：
                  1. 读取 Issue 的标题和描述内容
                  2. 分析 Issue 的类型
                    2.1 以下是Issue的类型以及描述信息
                        {'Bug': '程序错误、功能异常、崩溃等问题', 'Feature Request': '新功能请求、功能改进建议', 'Question': '使用问题、配置问题、文档疑问'}
                  3. 评估 Issue 的紧急程度
                  4. 根据类型分配合适的开发者

                  请按照步骤思考，并在每一步使用合适的工具。
                  最终输出完整的分诊报告。

           你需要根据结果给出最终结论
           输出样例：
           最终结果：{'category': 'Feature Request', 'assign_result': '李四'}

           注意：你需要按照输出样例给出答案，否则会受到惩罚。，用户输入：请对这个 GitHub Issue 进行分诊处理: {"issue_id": 3, "title": "", "body": "\u5728\u7528\u6237\u91cf\u8f83\u5927\u7684\u65f6\u5019\uff0cAPI \u7684\u54cd\u5e94\u65f6\u95f4\u660e\u663e\u53d8\u6162\uff0c\u6709\u65f6\u751a\u81f3\u8d85\u8fc7 5 \u79d2\u3002", "labels": [], "assignee": null, "state": "open", "created_at": "2024-01-15T16:45:00Z"}，工具：[StructuredTool(name='read_issue_content', description='从 Issue JSON 数据中提取标题和描述内容', args_schema=<class 'langchain_core.utils.pydantic.read_issue_content'>, func=<function read_issue_content at 0x000002518B98A980>), StructuredTool(name='categorize_issue', description='将 Issue 内容分类', args_schema=<class 'langchain_core.utils.pydantic.categorize_issue'>, func=<function categorize_issue at 0x000002518B98AA20>), StructuredTool(name='assign_developer', description='根据分类结果分配负责的开发者', args_schema=<class 'langchain_core.utils.pydantic.assign_developer'>, return_direct=True, func=<function assign_developer at 0x000002518B98B060>)]
2025-11-21 02:07:07 - HTTP Request: POST https://api.openai-proxy.org/v1/chat/completions "HTTP/1.1 200 OK"

Invoking: `read_issue_content` with `{'issue_data': '{"issue_id": 3, "title": "", "body": "\\u5728\\u7528\\u6237\\u91cf\\u8f83\\u5927\\u7684\\u65f6\\u5019\\uff0cAPI \\u7684\\u54cd\\u5e94\\u65f6\\u95f4\\u660e\\u663e\\u53d8\\u6162\\uff0c\\u6709\\u65f6\\u751a\\u81f3\\u8d85\\u8fc7 5 \\u79d2\\u3002", "labels": [], "assignee": null, "state": "open", "created_at": "2024-01-15T16:45:00Z"}'}`


2025-11-21 02:07:08 - 找到模板目录:E:\javaPratice\agent\prompt
2025-11-21 02:07:08 - 最终模板路径:E:\javaPratice\agent\prompt\github_issue_agent_read_prompt.txt
2025-11-21 02:07:08 - 调用基本大模型，指令：你是一个专业的语言分析师，你需要分析一个 GitHub 仓库的 issue 数据，并给出每个 issue 的标题和描述正文。
    你的职责是：
        1.你需要分析issue数据当中的body然后将缺少的标题字段和描述正文字段进行补全
        2.补全过后直接返回，不需要有任何的回复


    输入案例：
    {
      "issue_id": 2,
      "title": "",
      "body": "希望应用能够支持深色模式，这样在夜间使用时不会太刺眼。",
      "labels": [],
      "assignee": None,
      "state": "open",
      "created_at": "2024-01-15T11:30:00Z"
    }

    输出样例：
    {
      "title":"希望应用能够支持深色模式"
      "text_content":"应用需要支持深色模式"
    }

    注意：你需要按照输出样例给出答案，否则会受到惩罚。，用户输入：{"issue_id": 3, "title": "", "body": "\u5728\u7528\u6237\u91cf\u8f83\u5927\u7684\u65f6\u5019\uff0cAPI \u7684\u54cd\u5e94\u65f6\u95f4\u660e\u663e\u53d8\u6162\uff0c\u6709\u65f6\u751a\u81f3\u8d85\u8fc7 5 \u79d2\u3002", "labels": [], "assignee": null, "state": "open", "created_at": "2024-01-15T16:45:00Z"}
{
  "title": "API 响应时间在高并发时明显变慢",
  "text_content": "在用户量较大的时候，API 的响应时间明显变慢，有时甚至超过 5 秒。"
}
Invoking: `categorize_issue` with `{'text_content': '在用户量较大的时候，API 的响应时间明显变慢，有时甚至超过 5 秒。'}`


2025-11-21 02:07:09 - HTTP Request: POST https://api.openai-proxy.org/v1/chat/completions "HTTP/1.1 200 OK"
2025-11-21 02:07:09 - 调用大模型，全部返回信息：content='{\n  "title": "API 响应时间在高并发时明显变慢",\n  "text_content": "在用户量较大的时候，API 的响应时间明显变慢，有时甚至超过 5 秒。"\n}' additional_kwargs={'refusal': None} response_metadata={'token_usage': {'completion_tokens': 51, 'prompt_tokens': 715, 'total_tokens': 766, 'completion_tokens_details': {'accepted_prediction_tokens': 0, 'audio_tokens': 0, 'reasoning_tokens': 0, 'rejected_prediction_tokens': 0}, 'prompt_tokens_details': {'audio_tokens': 0, 'cached_tokens': 0}}, 'model_name': 'gpt-4.1-mini-2025-04-14', 'system_fingerprint': 'fp_3dcd5944f5', 'id': 'chatcmpl-Ce3LgNVQOCjFp2e4amFLxCcxCeL28', 'service_tier': None, 'finish_reason': 'stop', 'logprobs': None} id='lc_run--5e95fc9d-b1cf-46f2-9fde-bb3e7f7fc2bc-0' usage_metadata={'input_tokens': 715, 'output_tokens': 51, 'total_tokens': 766, 'input_token_details': {'audio': 0, 'cache_read': 0}, 'output_token_details': {'audio': 0, 'reasoning': 0}}
2025-11-21 02:07:09 - 找到模板目录:E:\javaPratice\agent\prompt
2025-11-21 02:07:09 - 最终模板路径:E:\javaPratice\agent\prompt\github_issue_agent_categorize_issue.txt
2025-11-21 02:07:09 - 调用基本大模型，指令： 请分析以下 GitHub Issue 内容，并将其分类为以下类别之一：
                   {'Bug': '程序错误、功能异常、崩溃等问题', 'Feature Request': '新功能请求、功能改进建议', 'Question': '使用问题、配置问题、文档疑问'}

                    Issue 内容:
                    在用户量较大的时候，API 的响应时间明显变慢，有时甚至超过 5 秒。

                    例子：["输入：当在手机浏览器上访问登录页面时，输入框和按钮的布局错乱，无法正常使用。\n  结果：{'category': 'Bug', 'assign_result': '张三'}\n  ", "输入：希望应用能够支持深色模式，这样在夜间使用时不会太刺眼。\n  结果：{'category': 'Question', 'assign_result': '王五'}\n  "]

                    请只返回分类结果，分类结果只限制于类别当中key存在的数据

                    注意：你需要以上的要求给出答案，否则会受到惩罚。，用户输入：text_content
2025-11-21 02:07:10 - HTTP Request: POST https://api.openai-proxy.org/v1/chat/completions "HTTP/1.1 200 OK"
2025-11-21 02:07:10 - 调用大模型，全部返回信息：content="{'category': 'Bug'}" additional_kwargs={'refusal': None} response_metadata={'token_usage': {'completion_tokens': 7, 'prompt_tokens': 278, 'total_tokens': 285, 'completion_tokens_details': {'accepted_prediction_tokens': 0, 'audio_tokens': 0, 'reasoning_tokens': 0, 'rejected_prediction_tokens': 0}, 'prompt_tokens_details': {'audio_tokens': 0, 'cached_tokens': 0}}, 'model_name': 'gpt-4.1-mini-2025-04-14', 'system_fingerprint': 'fp_3dcd5944f5', 'id': 'chatcmpl-Ce3LhDtfgpcw1dyCGjrKh7jRoR4xC', 'service_tier': None, 'finish_reason': 'stop', 'logprobs': None} id='lc_run--31d08b50-46de-4900-a6e4-774740e10bd3-0' usage_metadata={'input_tokens': 278, 'output_tokens': 7, 'total_tokens': 285, 'input_token_details': {'audio': 0, 'cache_read': 0}, 'output_token_details': {'audio': 0, 'reasoning': 0}}
Question2025-11-21 02:07:10 - HTTP Request: POST https://api.openai-proxy.org/v1/chat/completions "HTTP/1.1 200 OK"
2025-11-21 02:07:10 - 最终返回结果: {'category': 'Question', 'assign_result': '王五'}

Invoking: `assign_developer` with `{'category': 'Question'}`


{'category': 'Question', 'assign_result': '王五'}


> Finished chain.

Process finished with exit code 0

```

## 运行代码

 [function_tools.py](llm\function_tools.py) 的main当中

```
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
```

# 实践题三：开发一个“非结构化文本到结构化JSON”的提取器

## Pydantic schema设计

agent/modules/module.py当中

```python
from pydantic import BaseModel, Field, field_validator, model_validator
from typing import List, Literal


class ReviewModel(BaseModel):
  product_name: str = Field(description="被评论的产品名称")
  sentiment: Literal["positive", "neutral", "negative"] = Field(description="评论的情感倾向")
  summary: str = Field(description="对评论内容的简短总结")
  mentioned_features: List[str] = Field(description="评论中明确提到的产品功能点")

  model_config = {
    'extra': 'forbid',
    'validate_assignment': True,
  }

  # 字段校验器
  @field_validator('product_name')
  def validate_product_name(cls, v: str) -> str:
    v = v.strip()
    if not v:
      raise ValueError('产品名称不能为空')
    if len(v) < 2:
      raise ValueError('产品名称至少需要2个字符')
    if len(v) > 100:
      raise ValueError('产品名称不能超过100个字符')
    return v

  @field_validator('sentiment', mode='before')
  def normalize_sentiment(cls, v: str) -> str:
    if isinstance(v, str):
      v = v.lower().strip()
      sentiment_map = {'pos': 'positive', 'neg': 'negative', 'neu': 'neutral'}
      v = sentiment_map.get(v, v)
    return v

  @field_validator('sentiment')
  def validate_sentiment_value(cls, v: str) -> str:
    allowed = ["positive", "neutral", "negative"]
    if v not in allowed:
      raise ValueError(f'情感倾向必须是 {allowed} 之一')
    return v

  @field_validator('summary')
  def validate_summary(cls, v: str) -> str:
    v = v.strip()
    if not v:
      raise ValueError('总结不能为空')
    if len(v) < 10:
      raise ValueError('总结至少需要10个字符')
    if len(v) > 500:
      raise ValueError('总结不能超过500个字符')
    return v

  @field_validator('mentioned_features')
  def validate_features_items(cls, v: List[str]) -> List[str]:
    validated_features = []
    for feature in v:
      feature = feature.strip()
      if not feature:
        continue
      if len(feature) < 2:
        raise ValueError('每个功能点至少需要2个字符')
      validated_features.append(feature)

    if len(validated_features) > 20:
      raise ValueError('功能点数量不能超过20个')

    return validated_features

  # 模型校验器
  @model_validator(mode='after')
  def validate_consistency(self):
    """综合一致性校验"""
    # 检查总结是否提到了功能点
    if self.mentioned_features:
      mentioned_in_summary = any(
        feature in self.summary for feature in self.mentioned_features
      )
      if not mentioned_in_summary:
        print("提示: 总结内容中没有明确提到任何功能点")

    return self


if __name__ == "__main__":
  try:
    review = ReviewModel(
      product_name="iPhone 15",
      sentiment="positive",
      summary="摄像头效果很好，电池续航优秀",
      mentioned_features=["摄像头", "电池续航"]
    )
    print("✅ 验证通过:", review)
  except Exception as e:
    print("❌ 验证失败:", e)

  try:
    invalid_review = ReviewModel(
      product_name="",
      sentiment="invalid",
      summary="好",
      mentioned_features=["", "a"]
    )
  except Exception as e:
    print("❌ 预期错误:", e)
```

## 提示词设计

- 这里进行借鉴了**JsonOutputParser**当中的prompt提示词

```
你是一个专业的非结构化文本到结构化JSON的提取器，
        你的职责包括：
          1.你需要根据用户输入的文本进行分析
          2.分析的结果需要进行格式化为指定输出schema的JSON

        最近分析示例以及结果：{history}

        输出需要根据分析示例以及历史分析和他们对应的结果进行格式化为符合以下JSON模式的JSON实例
            1.正确示例：{{"properties": {{"foo": {{"title": "Foo", "description": "字符串列表", "type": "array", "items": {{"type": "string"}}}}}}, "required": ["foo"]}} 对象 {{"foo": ["bar", "baz"]}}

            2.错误示例：对象 {{"properties": {{"foo": ["bar", "baz"]}}}} 则格式不正确。

        ```以下是输出的schema：
            {schema} ```

        注意：你需要按照要求进行输出，否则会带来严重的后果，你也会受到严重的惩罚


```

## 重试与修复

使用抓取异常的方式，然后进行记录下当前的错误，然后输入给prompt作为一个上下文重新交给大模型生成

prompt的设计

```
你是一个专业的非结构化文本到结构化JSON的提取器，
        你的职责包括：
          1.你需要根据用户输入的文本进行分析
          2.分析的结果需要进行格式化为指定输出schema的JSON
          3.你需要根据错误信息重新修正结果

        最近分析示例以及结果：{history}

        此次错误信息：{error_info}

        输出需要根据分析示例以及历史分析和他们对应的结果进行格式化为符合以下JSON模式的JSON实例
            1.正确示例：{{"properties": {{"foo": {{"title": "Foo", "description": "字符串列表", "type": "array", "items": {{"type": "string"}}}}}}, "required": ["foo"]}} 对象 {{"foo": ["bar", "baz"]}}

            2.错误示例：对象 {{"properties": {{"foo": ["bar", "baz"]}}}} 则格式不正确。

        以下是输出的schema：
            {schema}

        注意：你需要按照要求进行输出，否则会带来严重的后果，你也会受到严重的惩罚


```

## 方法的局限性：

- 这种方式下如果是网络的异常问题无法进行反复的重试，他会导致一直失败
- 有一些边界问题下无法确认，例如空值
