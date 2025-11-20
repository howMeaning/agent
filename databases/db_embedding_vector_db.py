import logging
import os
import re
from typing import Any, List, Union, Sequence, Dict

import bs4
import ollama
import requests
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from pinecone import Pinecone, ServerlessSpec

from llm.model import OpenAiChatModel

load_dotenv()
logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

class ChromaVector:
  def __init__(self):
    self.embedding = OpenAiChatModel().getEmbeddings()
    self.chromaClient =Chroma(persist_directory="./chroma_db",embedding_function=OpenAiChatModel().getEmbeddings())
    self.apiKey = os.getenv("PINECONE_APIKEY")
    self.region = os.getenv("PINECONE_REGION")
    self.embeddingModel = os.getenv("OPENAI_CHAT_EMBEDDING_MODEL")
    self.dimension = 1536
    self.indexName = "agent"
    self.cloud = os.getenv("PINECONE_CLOUD")
    #当前pinecone的连接数据
    self.pc = None
    #当前索引数据
    self.index = None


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

  def split_data(self, ai_txt: str) -> list[Document]:
    """
    切割数据
    :param menu_data: 传入的要进行切割的数据
           separator:根据什么进行分割 默认是"\n"
    :return: 返回示例后的数据
    """

    #根据\n进行切分
    try:

      # 4.定义语义切分器(基于相似度分布的统计分位数)
      text_splitter = SemanticChunker(embeddings=self.embedding, breakpoint_threshold_amount=20)

      docs = text_splitter.create_documents([ai_txt])

      return docs

    except Exception as e:
      logger.error(f"切割数据失败，原因：{e}")
      return []

  def clean_text(self, text):
    """清理文本"""
    # 移除多余空白字符
    text = re.sub(r'\s+', ' ', text)
    # 移除特殊字符但保留中文、英文、数字和基本标点
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s.,!?;:，。！？；：]', '', text)
    return text.strip()

  def embedded(self, load_url: str, needToClear: bool = True, batchSize: int = 100) -> bool:
    """
    对现有数据库的数据进行向量化
    :return: 是否向量化成功 True是成功，False是失败
    """
    #进行初始化数据
    try:
      #如果当前数据库当中存在数据则需要清除当前index当中的内容
      if needToClear:
        self.delete_all_items_vector_data(self.indexName)

      #提取核心内容并清洗
      text = self.extract_main_content(url=load_url)

      #进行切割
      split_text = self.split_data(text)

      #进行切割数据
      logger.info(f"切分后的数据:{split_text}")

      #批量上传
      document_metadata = []
      final_docs_text = []
      for item_index, item in enumerate(split_text):
        #上传的数据record_id, vector, metadata

        #获取当前的向量模型
        vector = self.get_embedding_model(item.page_content)
        #构建当前的元数据
        if vector and len(vector) == self.dimension:

          metadata = {
            "content": item.page_content,
            "item_index": item_index,
            "source": load_url
          }

          document_metadata.append(metadata)
          final_docs_text.append(item.page_content)
          #批量上传
          if len(final_docs_text) >= batchSize:
            #如果当前数值到达临界值，进行上传
            self.chromaClient.add_texts(
              texts=final_docs_text,
              metadatas=document_metadata
            )
            #重置当前数据
            final_docs_text = []

      if final_docs_text and len(final_docs_text) > 0 and len(final_docs_text) < batchSize:
        self.chromaClient.add_texts(
          texts=final_docs_text,
          metadatas=document_metadata
        )
      logger.info("向量数据成功")
      return True
    except Exception as e:
      logger.error(f"向量化失败，错误数据：{e}")
      raise

  def get_embedding_model(self, text: str) -> Union[List, Sequence]:
    from llm.model import OpenAiChatModel

    try:
      embedding = OpenAiChatModel().getEmbeddings()

      resp = embedding.embed_query(text=text)
      #如果当前响应码是否为200

      if resp :
        return resp

      return []
    except Exception as e:
      logger.error(f"数据向量化失败，错误信息:{e}")
      return []

  def similar_search_items(self, query, tok_key=1) -> List[str] | List[dict[str, Any]] | None:
    """
    具体查询items的参数
    :param query: 查询参数
    :param tok_key: 返回的数据条数
    :return:
    """
    logger.info(f"查询参数：{query}")
    query_vector = self.get_embedding_model(query)
    logger.info(f"查询参数向量化:{query_vector}")

    if not query_vector and len(query_vector) != self.dimension:
      logger.error("向量查询失败，当前维度不匹配或者查询到的数据不存在")
      return []

    #向量检索
    result = self.chromaClient.similarity_search_by_vector_with_relevance_scores(
      embedding=query_vector,
      k=tok_key,
    )

    logger.info(f"向量搜索得到结果：{result}")

    similar_result=[]
    for doc, score in result:
      match_item = {
        "id": doc.id,
        "score": float(score),
        "source": doc.metadata.get('source'),
        "content": doc.metadata.get('content'),
        "line_number": doc.metadata.get('item_index')
      }
      similar_result.append(match_item)
    logger.info(f"最终获取到的数据:{similar_result}")
    return similar_result

  def delete_all_items_vector_data(self, indexName: str = None) -> bool:
    """
    从向量数据库当中删除所有的数据
    :param indexName:
    :return:
    """
    try:
      if not self.chromaClient:
        logger.error("删除向量数据失败，当前 Chroma 未初始化")
        return False

      # 重置collection
      self.chromaClient.reset_collection()
      logger.info("成功删除所有向量数据")

      return True
    except Exception as e:
      logger.error(f"删除所有向量数据失败，失败信息：{e}")
      return False


if __name__ == '__main__':
  chromaVector = ChromaVector()
  chromaClient = chromaVector.chromaClient
  # print(chromaClient.embedded(load_url="https://blog.csdn.net/qq_37132495/article/details/134977744",needToClear=False))
  print(chromaVector.similar_search_items("什么是回表", 3))






