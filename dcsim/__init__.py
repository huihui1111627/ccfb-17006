"""数据中心处理器降频容量模拟系统。

模块:
  physics   - 频率/温度/功耗物理模型与解析预测
  topology  - 机房/机柜/进风温度/功耗上限拓扑
  engine    - 向量化时序模拟引擎
  stress    - 压测协议
  detect    - 遥测采样降频诊断
  capacity  - 校正容量模型、机器测算与流量分配
  viz_export- 可视化数据导出
"""

__version__ = "1.0.0"
