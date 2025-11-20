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