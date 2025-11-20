import logging
import os
import mysql.connector
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logging = logging.getLogger(__name__)

class DataBaseConnection:
  def __init__(self):
    self.connection=None
    self.cursor=None
    self.host = os.getenv('DATABASE.MYSQL.HOST')
    self.port = os.getenv('DATABASE.MYSQL.PORT')
    self.username = os.getenv('DATABASE.MYSQL.USERNAME')
    self.passport = os.getenv('DATABASE.MYSQL.PASSPORT')
    self.database = os.getenv('DATABASE.MYSQL.DATABASE')

  def __enter__(self):
    if self.connect():
       return self
    else:
      raise Exception("建立数据库连接失败")

  def __exit__(self, exc_type, exc_val, exc_tb):
    if self.disConnect():
      return self
    else:
      raise Exception("关闭数据库失败")

  def connect(self) -> bool:
    try:
      self.connection = mysql.connector.connect(
        host=self.host,
        port=self.port,
        user=self.username,
        password=self.passport,
        database=self.database
      )

      if self.connection.is_connected():
        self.cursor = self.connection.cursor(dictionary=True)
        logging.info(f"建立数据库连接成功，数据库：{self.database}")
        return True
    except  mysql.connector.Error as e:
      logging.error(f"建立数据库失败，数据库：{self.database}，原因：{e}")
      return False

  def disConnect(self) -> bool:
    try:
      if self.cursor:
        self.cursor.close()
        self.cursor = None

      if self.connection:
        self.connection.close()
        logging.info("关闭数据库连接成功")
        self.connection = None
      return True
    except  mysql.connector.Error as e:
      logging.error(f"关闭数据库失败，数据库：{self.database}，原因：{e}")
      raise


if __name__ == '__main__':
    with DataBaseConnection() as db:
      query="select * from users"
      db.cursor.execute(query)
      print(db.cursor.fetchall())



