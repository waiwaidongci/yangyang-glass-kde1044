from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class BlindScoreCreate(BaseModel):
    # 故意允许额外字段：验收脚本可能使用 source_run_id/original_run_id 等别名。
    model_config = ConfigDict(extra='allow', str_strip_whitespace=True)

    run_id: int | None = Field(default=None, gt=0)
    source_run_id: int | None = Field(default=None, gt=0)
    original_run_id: int | None = Field(default=None, gt=0)
    dataset_id: int | None = Field(default=None, gt=0)
    blind_dataset_id: int | None = Field(default=None, gt=0)
    batch_id: int | None = Field(default=None, gt=0)
    label: str | None = Field(default=None, max_length=140)
    rows: list[dict[str, Any]] | None = None
    records: list[dict[str, Any]] | None = None
    csv: str | None = None
    target_sessions: list[str] | None = None
    sessions: list[str] | None = None


class BlindSign(BaseModel):
    model_config = ConfigDict(extra='allow', str_strip_whitespace=True)
    note: str = Field(default='', max_length=1000)


class BlindSupplement(BaseModel):
    model_config = ConfigDict(extra='allow')
    rows: list[dict[str, Any]] | None = None
    records: list[dict[str, Any]] | None = None
    csv: str | None = None
    batch_id: int | None = None
