"""科技馆参观路径分型与展项迁位复盘分析包。

模块划分
--------
- io:        读取并校验八张来源表
- network:   分布局/无障碍条件的可达性与最短路径
- episodes:  家庭级停留、经过、排队、整场活动参与的证据判定
- features:  家庭级特征与按观测覆盖/面积归一的可比指标
- typology:  可重复的 KMeans 分型、留出日稳定性与跨期类型对应
- crowding:  同窗在场量、容量压力与队列外溢归因
- plans:     改造方案保留体验核算与核准门槛
"""

__all__ = [
    "io",
    "network",
    "episodes",
    "features",
    "typology",
    "crowding",
    "plans",
]
