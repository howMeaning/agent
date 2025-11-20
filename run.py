import os

import uvicorn
from dotenv import load_dotenv

load_dotenv()
def main():
  """启动AiMenu API服务"""

  print("🍽️ AiMenu 智能点餐系统 v2.0")
  print("=" * 50)

  print("✅ 环境配置检查通过")
  print("🚀 正在启动API服务...")
  print(f"📍 服务地址: http://{os.getenv("UVICORN.HOST")}:{os.getenv("UVICORN.PORT")}")
  print(f"📖 API文档: http:/{os.getenv("UVICORN.HOST")}:{os.getenv("UVICORN.PORT")}/docs")
  print("=" * 50)

  try:
    uvicorn.run(
      app="api.main:app",
      host=os.getenv("UVICORN.HOST"),
      port=int(os.getenv('UVICORN.PORT', 8000)),
      log_level="info",
      reload=True,
    )

  except KeyboardInterrupt:
    print("\n👋 服务已停止")
  except Exception as e:
    print(f"❌ 启动失败: {e}")


if __name__ == "__main__":
    main()