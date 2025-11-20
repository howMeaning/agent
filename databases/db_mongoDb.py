import os
from dotenv import load_dotenv
from langchain_mongodb import MongoDBChatMessageHistory
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure

load_dotenv()
class MongoDbConfig:

  def __init__(self):
    self.uri=os.environ['MONGODB_URI']
    self.database=os.environ['MONGODB_DATABASE']
    self.collection=os.environ['MONGODB_COLLECTION']

  def getMongoDbHistoryFromModel(self, session_id:str) -> MongoDBChatMessageHistory:
    try:
      connection_string = f"{self.uri.rstrip('/')}/{self.database}"
      mongoDbChatMessageHistory = MongoDBChatMessageHistory(
        session_id=session_id,
        connection_string=connection_string,
        database_name=self.database,
        collection_name=self.collection
      )
      return mongoDbChatMessageHistory
    except Exception as e:
      raise e

  def getMongoDbHistoryConnect(self):
    client = MongoClient('mongodb://localhost:27017/')

    # 或者带认证的连接
    # client = MongoClient('mongodb://username:password@localhost:27017/')

    try:
      # 检查连接
      client.admin.command('ping')
      print("MongoDB 连接成功")
    except ConnectionFailure:
      print("MongoDB 连接失败")