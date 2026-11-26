from sqlalchemy import JSON, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class BlindBatch(Base):
    """一批盲验或晚到补录记录。跨批同一性由测件编号图另行计算。"""

    __tablename__ = 'blind_batches'

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str | None] = mapped_column(String(140), nullable=True)
    source_run_id: Mapped[int | None] = mapped_column(ForeignKey('analysis_runs.id'), nullable=True, index=True)
    rows: Mapped[list] = mapped_column(JSON)
    checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_by: Mapped[int | None] = mapped_column(ForeignKey('accounts.id'), nullable=True)
    created_at: Mapped[str] = mapped_column(String(32))


class BlindScore(Base):
    """一份盲验平均对数密度及其签发/独立性留档。"""

    __tablename__ = 'blind_scores'

    id: Mapped[int] = mapped_column(primary_key=True)
    label: Mapped[str | None] = mapped_column(String(140), nullable=True)
    source_run_id: Mapped[int] = mapped_column(ForeignKey('analysis_runs.id'), index=True)
    dataset_id: Mapped[int | None] = mapped_column(ForeignKey('datasets.id'), nullable=True, index=True)
    batch_id: Mapped[int | None] = mapped_column(ForeignKey('blind_batches.id'), nullable=True, index=True)

    # 被评分的盲验记录与目标场次节点。原始记录可能直接随请求提交。
    rows: Mapped[list] = mapped_column(JSON)
    target_nodes: Mapped[list] = mapped_column(JSON)
    target_sessions: Mapped[list] = mapped_column(JSON)

    status: Mapped[str] = mapped_column(String(20), index=True, default='unsigned')
    independent: Mapped[bool] = mapped_column(default=True, index=True)
    mean_log_density: Mapped[float | None] = mapped_column(Float, nullable=True)
    score_detail: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    independence_report: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    basis: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    # 签发时冻结的分数与依据；之后即使状态变为 withdrawn 也不覆盖。
    signed_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    signed_basis: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    archive: Mapped[list] = mapped_column(JSON, default=list)

    created_by: Mapped[int | None] = mapped_column(ForeignKey('accounts.id'), nullable=True)
    created_at: Mapped[str] = mapped_column(String(32))
    updated_at: Mapped[str | None] = mapped_column(String(32), nullable=True)
    signed_by: Mapped[int | None] = mapped_column(ForeignKey('accounts.id'), nullable=True)
    signed_at: Mapped[str | None] = mapped_column(String(32), nullable=True)
    sign_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    withdrawn_at: Mapped[str | None] = mapped_column(String(32), nullable=True)
    withdraw_reason: Mapped[str | None] = mapped_column(Text, nullable=True)


class BlindHandover(Base):
    """一次交班快照；当前交班接口也会动态过滤仍独立的结果。"""

    __tablename__ = 'blind_handovers'

    id: Mapped[int] = mapped_column(primary_key=True)
    source_run_id: Mapped[int | None] = mapped_column(ForeignKey('analysis_runs.id'), nullable=True, index=True)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    item_ids: Mapped[list] = mapped_column(JSON)
    items: Mapped[list] = mapped_column(JSON)
    withdrawn_item_ids: Mapped[list] = mapped_column(JSON, default=list)
    created_by: Mapped[int | None] = mapped_column(ForeignKey('accounts.id'), nullable=True)
    created_at: Mapped[str] = mapped_column(String(32))


# 不同命名习惯下的模型别名；都映射到同一张表/同一行为。
BlindVerification = BlindScore
BlindResult = BlindScore
BlindReview = BlindScore
BlindSignoff = BlindScore
BlindSupplement = BlindBatch
BlindRecordBatch = BlindBatch
