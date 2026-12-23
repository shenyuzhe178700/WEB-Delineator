# -*- coding: utf-8 -*-
"""Central registry of bay-type and result-status labels.

Labels are produced in three places (automatic router, solver-internal role
resolution, and extra-family manifests).  Keeping them in one module makes the
contract auditable and prevents new labels from silently missing batch
summaries or documentation.
"""

from __future__ import annotations

# Labels produced by the automatic feature router (router.choose_route).
ROUTING_LABELS: frozenset[str] = frozenset(
    {
        "headland_single",               # 普通双岸岬角/湾颈/一般单水道
        "headland_multichannel",         # 严格多狭水道（东山湾型，路由层标签）
        "narrow_connector_strict",       # 严格单狭水道
        "island_chain",                  # 双大陆岸锚定岛链
        "uncertain",                     # 证据接近，自动双跑再统一 QA 择优
    }
)

# Only these automatic route classes retain the restored v19 solver. Ordinary
# ``headland_single`` bays always use the coastline-first implementation.
LEGACY_SPECIAL_ROUTE_LABELS: frozenset[str] = frozenset(
    {
        "headland_multichannel",
        "narrow_connector_strict",
    }
)

# Labels resolved by the vendored headland solver after a successful run.
# They describe structural roles that can only be confirmed after the final
# water polygon exists (compound mouth, leak seals, narrow channel method).
SOLVER_ROLE_LABELS: frozenset[str] = frozenset(
    {
        "headland_single",
        "headland_multichannel_clustered",     # 岛岸复合湾口（含岛屿内侧岸线）
        "headland_single_with_leak_seals",     # 主湾口 + 独立测漏封堵
        "narrow_connector_single_channel",     # 稳定外通瓶颈/外会聚岬角方法
        "headland_channel",                    # 显式 --mode headland / 异常兜底
    }
)

# Labels produced by the extra-family solvers (extras.*).
EXTRA_LABELS: frozenset[str] = frozenset(
    {
        "island_same_shore_headland",          # 单岛凹岸，湾口两端点在同岛
        "island_same_shore_headland_multi_bay",# 岛屿多湾名单级 workflow 标签
        "manual_hint_open_coast",              # 开放岸段隔离补救
    }
)

# Solver role labels that must survive the router/solver merge because they
# encode structure that routing alone cannot know.
PROTECTED_SOLVER_ROLES: frozenset[str] = frozenset(
    {
        "headland_multichannel_clustered",
        "headland_single_with_leak_seals",
    }
)

# Solver role labels deliberately suppressed in auto mode so a loose bay neck
# cannot masquerade as a strict narrow connector.
SUPPRESSED_SOLVER_ROLES: frozenset[str] = frozenset(
    {
        "narrow_connector_single_channel",
    }
)

# Unified QA and human-confirmed status values.
RESULT_STATUS: frozenset[str] = frozenset(
    {
        "PASS",
        "REVIEW",
        "FAILED",
        "USER_CONFIRMED_FINAL",
    }
)

ALL_LABELS: frozenset[str] = (
    ROUTING_LABELS | SOLVER_ROLE_LABELS | EXTRA_LABELS
)
