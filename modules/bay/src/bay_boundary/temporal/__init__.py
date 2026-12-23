# -*- coding: utf-8 -*-
"""多时相水体提取与平均高潮线反演（专利实施例 S1/S2）。

S1：多时相多光谱遥感影像获取与水体提取。
S2：长时序水体频率与潮位约束的平均高潮线近似反演。
"""

from .pipeline import run_temporal_pipeline

__all__ = ["run_temporal_pipeline"]