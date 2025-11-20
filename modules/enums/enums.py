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