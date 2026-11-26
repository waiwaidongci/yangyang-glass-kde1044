from enum import StrEnum


class Role(StrEnum):
    ADMIN = 'admin'
    ANALYST = 'analyst'
    VIEWER = 'viewer'


class RunStatus(StrEnum):
    COMPLETED = 'completed'
    FAILED = 'failed'


class Decision(StrEnum):
    APPROVED = 'approved'
    REJECTED = 'rejected'


class BlindStatus(StrEnum):
    # 已计算但未签发；若当前已发现同源场次则为 blocked。
    UNSIGNED = 'unsigned'
    BLOCKED = 'blocked'
    SIGNED = 'signed'
    # 曾签发并留档，后被晚到记录连接到原运行场次，从交班撤下。
    WITHDRAWN = 'withdrawn'
    # 兼容部分测试/接口使用的 revoked 词汇；响应中同时返回两个别名。
    REVOKED = 'revoked'
