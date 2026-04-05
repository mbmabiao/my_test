# config_client.py
from tigeropen.tiger_open_config import TigerOpenClientConfig

def get_client_config():
    """
    从配置文件 (.properties) 加载 TigerOpen API 配置
    文件示例见官方文档：https://quant.itigerup.com/#developer
    """
    client_config = TigerOpenClientConfig(
        props_path=r'D:\code\trading\my_test\engine\live\tiger\tiger_openapi_config.properties'
    )
    return client_config