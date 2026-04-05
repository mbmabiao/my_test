from tigeropen.common.consts import Market, SecurityType, Currency
from tigeropen.common.util.contract_utils import stock_contract
from tigeropen.common.util.order_utils import (
    market_order,
    limit_order,
    stop_order,
    stop_limit_order,
    trail_order,
    order_leg
)
from tigeropen.trade.trade_client import TradeClient
from config import get_client_config   # ✅ 用你自己写的 config.py
import pprint


# 初始化 TradeClient
trade_client = TradeClient(get_client_config())

# 方法1: 本地构造合约
contract = stock_contract(symbol='TIGR', currency='USD')

# 方法2: 联网获取合约（推荐）
stock_contract = trade_client.get_contracts(symbol='TIGR')[0]

# 创建限价单
#stock_order = limit_order(
#    account=get_client_config().account,
#    contract=stock_contract,
#    action='BUY',
#    quantity=100,
#    limit_price=1
#)


# 创建市价单：买入 10 股
stock_order = market_order(
    account=get_client_config().account,
    contract=contract,
    action='BUY',   # 'BUY' 或 'SELL'
    quantity=10
)




# 提交订单
trade_client.place_order(stock_order)
order_dict = stock_order.to_dict()
pprint.pprint(order_dict, indent=2, width=100)

#print(type(stock_order))        # 看对象类型
#print(dir(stock_order))         # 列出可用属性和方法
#order_dict = stock_order.to_dict()
#pprint.pprint(stock_order.__dict__, indent=2, width=100)