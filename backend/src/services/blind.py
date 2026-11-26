"""盲验评分、签发、晚到补录与交班独立性复核。"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import threading
from typing import Any

import numpy as np
from fastapi import HTTPException
from sqlalchemy import select

from src.config.database import ImmediateSession, Session
from src.constants.workflow import BlindStatus, Role
from src.domain.blind import BlindRegistry, SessionGraph, selected_bandwidth_from_result, used_sessions_from_rows
from src.domain.kde import GaussianKDE
from src.models.blind import BlindBatch, BlindHandover, BlindVerification
from src.models.dataset import Dataset
from src.models.run import Run
from src.utils.time import utc_stamp

DIAMETER_MIN = 5.0
DIAMETER_MAX = 60.0
OPERATION_LOCK = threading.RLock()


def immediate_session_for(caller_session):
    """优先用配置中的 IMMEDIATE 工厂；测试替换数据库引擎时跟随调用方绑定。"""
    try:
        configured_bind = ImmediateSession.kw.get('bind')
        caller_bind = getattr(caller_session, 'bind', None)
        if caller_bind is not None:
            url = caller_bind.url
            in_memory = (
                str(url.drivername).startswith('sqlite')
                and (url.database in (None, '', ':memory:') or 'mode=memory' in (url.query or {}))
            )
            if in_memory:
                # 两个独立的 :memory: engine 不共享表；跟随测试/调用方引擎，
                # 进程锁负责并发串行化。
                return Session(bind=caller_bind, expire_on_commit=False)
            if configured_bind is not None and (
                caller_bind is configured_bind or url == configured_bind.url
            ):
                return ImmediateSession()
            return Session(bind=caller_bind, expire_on_commit=False)
    except Exception:
        pass
    return ImmediateSession()


def value_of(payload: Any, *names: str, default: Any = None) -> Any:
    if payload is None:
        return default
    if isinstance(payload, dict):
        for name in names:
            if name in payload and payload[name] is not None:
                return payload[name]
        return default
    for name in names:
        if hasattr(payload, name):
            value = getattr(payload, name)
            if value is not None:
                return value
    return default


def _checksum(rows: list[dict[str, Any]]) -> str:
    encoded = json.dumps(rows, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def coerce_blind_rows(payload: Any) -> list[dict[str, Any]]:
    """接受 rows/records 列表或 csv 文本；盲验记录不要求 split。"""
    raw_rows = value_of(payload, 'rows', 'records', 'items', 'measurements')
    if raw_rows is None:
        csv_text = value_of(payload, 'csv', 'csv_text', 'content', 'data')
        if csv_text is not None:
            reader = csv.DictReader(io.StringIO(str(csv_text).removeprefix('﻿'), newline=''))
            raw_rows = list(reader)
    if raw_rows is None:
        return []
    if not isinstance(raw_rows, list):
        raise ValueError('盲验记录 rows/records 必须是列表')

    rows: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_rows, start=2):
        if not isinstance(raw, dict):
            raise ValueError(f'第 {index} 行盲验记录必须是对象')
        item_id = value_of(raw, 'id', 'item_id', 'tube_id', 'specimen_id')
        session = value_of(raw, 'session', 'session_id', 'session_name')
        diameter = value_of(raw, 'diameter_mm', 'diameter', 'value', 'x')
        if item_id in (None, '') or session in (None, ''):
            raise ValueError(f'第 {index} 行盲验记录缺少 id 或 session')
        try:
            diameter_value = float(diameter)
            if diameter_value != diameter_value or diameter_value in (float('inf'), float('-inf')):
                raise ValueError
            if not DIAMETER_MIN <= diameter_value <= DIAMETER_MAX:
                raise ValueError
        except (TypeError, ValueError) as error:
            raise ValueError(
                f'第 {index} 行盲验口径须为 {DIAMETER_MIN:g}–{DIAMETER_MAX:g} mm 的有限数值'
            ) from error
        row = {
            'id': str(item_id).strip(),
            'session': str(session).strip(),
            'diameter_mm': diameter_value,
        }
        bench = value_of(raw, 'bench', 'bench_id', 'instrument')
        if bench not in (None, ''):
            row['bench'] = str(bench).strip()
        batch = value_of(raw, 'batch', 'batch_id', 'cohort', 'source_batch')
        if batch not in (None, ''):
            row['batch'] = str(batch)
        split = value_of(raw, 'split')
        if split not in (None, ''):
            row['split'] = str(split)
        rows.append(row)
    return rows


def dataset_node(dataset_id: int, session: str) -> str:
    return f'dataset:{dataset_id}:{session}'


def blind_batch_node(batch_id: int, session: str, batch_label: str | None = None) -> str:
    # 同一补录请求中可能装着多个来源批；保留行内 batch 名，避免跨批同名误并。
    label = batch_label or '_'
    return f'blind_batch:{batch_id}:{label}:{session}'


def verification_node(verification_id: int, session: str) -> str:
    return f'blind_verification:{verification_id}:{session}'


def build_graph(session) -> SessionGraph:
    graph = SessionGraph()

    for dataset in session.scalars(select(Dataset)).all():
        for row in dataset.rows or []:
            node = dataset_node(dataset.id, row['session'])
            graph.add_node(node)
            graph.add_item_link(row['id'], node)

    for batch in session.scalars(select(BlindBatch)).all():
        for row in batch.rows or []:
            node = blind_batch_node(batch.id, row['session'], row.get('batch'))
            graph.add_node(node)
            graph.add_item_link(row['id'], node)

    for verification in session.scalars(select(BlindVerification)).all():
        for row in verification.rows or []:
            node = verification_node(verification.id, row['session'])
            graph.add_node(node)
            graph.add_item_link(row['id'], node)

    return graph


def used_nodes_for_run(session, run: Run) -> tuple[set[str], dict[str, list[str]], int]:
    dataset = session.get(Dataset, run.dataset_id)
    if dataset is None:
        raise LookupError('原运行引用的台账不存在')
    groups = used_sessions_from_rows(dataset.rows)
    nodes = set()
    for row in dataset.rows:
        if row.get('split') in ('fit', 'holdout'):
            nodes.add(dataset_node(dataset.id, row['session']))
    return nodes, groups, dataset.id


def _score_for_run(run: Run, dataset: Dataset, blind_rows: list[dict[str, Any]]) -> dict[str, Any]:
    bandwidth = selected_bandwidth_from_result(run.result)
    fit_values = [row['diameter_mm'] for row in dataset.rows if row.get('split') == 'fit']
    if not fit_values:
        raise ValueError('原运行缺少拟合测件，无法复用口径模型')
    model = GaussianKDE(np.asarray(fit_values, dtype=float), bandwidth)
    values = [row['diameter_mm'] for row in blind_rows]
    detail = {
        'mean_log_density': model.mean_log_density(values),
        'n': len(blind_rows),
        'bandwidth_mm': float(bandwidth),
        'kernel_count': len(fit_values),
        'model_kind': 'original_fit_centers_selected_bandwidth_v1',
    }
    all_model = GaussianKDE(
        np.asarray([row['diameter_mm'] for row in dataset.rows], dtype=float),
        bandwidth,
    )
    detail['report_refit_mean_log_density'] = all_model.mean_log_density(values)
    return detail


def verification_info(v: BlindVerification) -> dict[str, Any]:
    independence = v.independence_report or {}
    active = v.status == BlindStatus.SIGNED.value and bool(v.independent)
    return {
        'id': v.id,
        'label': v.label,
        'source_run_id': v.source_run_id,
        'run_id': v.source_run_id,
        'dataset_id': v.dataset_id,
        'batch_id': v.batch_id,
        'status': v.status,
        'state': v.status,
        'lifecycle_status': v.status,
        'signature_status': BlindStatus.SIGNED.value if v.signed_at else v.status,
        'independence_status': 'independent' if v.independent else 'lost',
        'independent': bool(v.independent),
        'is_independent': bool(v.independent),
        'signable': v.status in (BlindStatus.UNSIGNED.value, BlindStatus.BLOCKED.value) and bool(v.independent),
        'can_sign': v.status == BlindStatus.UNSIGNED.value and bool(v.independent),
        'active': active,
        'active_in_handover': active,
        'withdrawn': v.status == BlindStatus.WITHDRAWN.value or (v.status == BlindStatus.SIGNED.value and not v.independent),
        'revoked': v.status == BlindStatus.WITHDRAWN.value or (v.status == BlindStatus.SIGNED.value and not v.independent),
        'handover_status': 'active' if active else ('withdrawn' if v.signed_at else 'not_signed'),
        'mean_log_density': v.mean_log_density,
        'blind_mean_log_density': v.mean_log_density,
        'average_log_density': v.mean_log_density,
        'fit_model_mean_log_density': v.mean_log_density,
        'avg_log_density': v.mean_log_density,
        'signed_score': v.signed_score,
        'score': v.score_detail,
        'result': {
            'mean_log_density': v.mean_log_density,
            **(v.score_detail or {}),
            'independent': bool(v.independent),
            'status': v.status,
        },
        'score_detail': v.score_detail,
        'report_refit_mean_log_density': (v.score_detail or {}).get('report_refit_mean_log_density'),
        'full_refit_mean_log_density': (v.score_detail or {}).get('report_refit_mean_log_density'),
        'refit_mean_log_density': (v.score_detail or {}).get('report_refit_mean_log_density'),
        'independence': independence,
        'independence_report': independence,
        'basis': v.basis,
        'signed_basis': v.signed_basis,
        'archive': v.archive or [],
        'target_sessions': v.target_sessions or [],
        'target_nodes': v.target_nodes or [],
        'row_count': len(v.rows or []),
        'created_by': v.created_by,
        'created_at': v.created_at,
        'updated_at': v.updated_at,
        'signed_by': v.signed_by,
        'signed_at': v.signed_at,
        'sign_note': v.sign_note,
        'withdrawn_at': v.withdrawn_at,
        'withdraw_reason': v.withdraw_reason,
    }


def list_verifications(session, actor: Any = None, source_run_id: int | None = None):
    statement = select(BlindVerification).order_by(BlindVerification.id.desc()).limit(200)
    if source_run_id is not None:
        statement = statement.where(BlindVerification.source_run_id == source_run_id)
    rows = list(session.scalars(statement))
    if actor is not None and getattr(actor, 'role', None) == Role.VIEWER:
        rows = [row for row in rows if row.status == BlindStatus.SIGNED.value and row.independent]
    return [verification_info(row) for row in rows]


def get_verification(session, verification_id: int, actor: Any = None) -> BlindVerification:
    row = session.get(BlindVerification, verification_id)
    if row is None:
        raise LookupError('找不到盲验结果')
    if actor is not None and getattr(actor, 'role', None) == Role.VIEWER:
        if not (row.status == BlindStatus.SIGNED.value and row.independent):
            raise LookupError('找不到可查看的盲验结果')
    return row


def _resolve_blind_rows(session, payload: Any, run: Run) -> tuple[list[dict[str, Any]], int | None, int | None]:
    rows = coerce_blind_rows(payload)
    if rows:
        return rows, value_of(payload, 'batch_id'), None

    blind_dataset_id = value_of(
        payload, 'blind_dataset_id', 'other_dataset_id', 'target_dataset_id', 'specimen_dataset_id'
    )
    if blind_dataset_id is None:
        candidate = value_of(payload, 'dataset_id')
        if candidate is not None and int(candidate) != run.dataset_id:
            blind_dataset_id = candidate
    if blind_dataset_id is not None:
        dataset = session.get(Dataset, int(blind_dataset_id))
        if dataset is None:
            raise LookupError('找不到盲验台账')
        return [dict(row) for row in dataset.rows], dataset.id, None

    batch_id = value_of(payload, 'blind_batch_id', 'batch_id')
    if batch_id is not None:
        batch = session.get(BlindBatch, int(batch_id))
        if batch is None:
            raise LookupError('找不到盲验批次')
        return [dict(row) for row in batch.rows], None, batch.id

    # 未给另一批数据时，允许直接按 target ids/sessions 从原台账选行；
    # 这些场次通常会被独立性检查拦截。
    candidate = value_of(payload, 'dataset_id')
    if candidate is not None:
        dataset = session.get(Dataset, int(candidate))
        if dataset is None:
            raise LookupError('找不到台账')
        return [dict(row) for row in dataset.rows], dataset.id, None
    raise ValueError('请提供另一批盲验测件 rows/records/csv，或 blind_dataset_id/batch_id')


def create_verification(session, payload: Any, actor: Any = None) -> dict[str, Any]:
    run_id = value_of(payload, 'source_run_id', 'original_run_id', 'run_id')
    if run_id is None:
        raise ValueError('请提供原运行编号 run_id')
    run = session.get(Run, int(run_id))
    if run is None:
        raise LookupError('找不到原运行')
    if run.status != 'completed' or not run.result:
        raise ValueError('原运行尚未成功完成，不能复用其口径模型')
    source_dataset = session.get(Dataset, run.dataset_id)

    rows, dataset_id, existing_batch_id = _resolve_blind_rows(session, payload, run)
    if not rows:
        raise ValueError('盲验批次没有测件记录')

    requested_sessions = value_of(payload, 'target_sessions', 'sessions', default=None)
    if isinstance(requested_sessions, str):
        requested_sessions = [requested_sessions]
    if requested_sessions:
        requested = {str(x) for x in requested_sessions}
        rows = [row for row in rows if row['session'] in requested]
        if not rows:
            raise ValueError('指定的盲验场次中没有测件记录')

    # 原始行请求先落一个 BlindBatch，使补录图和后续追加有稳定节点命名空间。
    batch_id = existing_batch_id
    if batch_id is None and dataset_id is None:
        batch = BlindBatch(
            name=value_of(payload, 'batch_name', 'name', 'label'),
            source_run_id=run.id,
            rows=rows,
            checksum=_checksum(rows),
            created_by=getattr(actor, 'id', None),
            created_at=utc_stamp(),
        )
        session.add(batch)
        session.flush()
        batch_id = batch.id

    if dataset_id is not None:
        target_nodes = sorted({dataset_node(dataset_id, row['session']) for row in rows})
    elif batch_id is not None:
        target_nodes = sorted({
            blind_batch_node(batch_id, row['session'], row.get('batch'))
            for row in rows
        })
    else:
        target_nodes = sorted({verification_node(0, row['session']) for row in rows})

    score_detail = _score_for_run(run, source_dataset, rows)
    used_nodes, used_groups, source_dataset_id = used_nodes_for_run(session, run)

    verification = BlindVerification(
        label=value_of(payload, 'label', 'name', default=f'盲验评分 #{run.id}'),
        source_run_id=run.id,
        dataset_id=dataset_id,
        batch_id=batch_id,
        rows=rows,
        target_nodes=[node for node in target_nodes if not node.startswith('blind_verification:0:')],
        target_sessions=sorted({row['session'] for row in rows}),
        status=BlindStatus.UNSIGNED.value,
        independent=True,
        mean_log_density=score_detail['mean_log_density'],
        score_detail=score_detail,
        archive=[],
        created_by=getattr(actor, 'id', None),
        created_at=utc_stamp(),
    )
    if not verification.target_nodes:
        session.add(verification)
        session.flush()
        verification.target_nodes = sorted({verification_node(verification.id, row['session']) for row in rows})
    session.add(verification)
    session.flush()

    graph = build_graph(session)
    report = graph.independence_report(verification.target_nodes, used_nodes)
    verification.independent = report['independent']
    verification.independence_report = report
    verification.status = BlindStatus.UNSIGNED.value if report['independent'] else BlindStatus.BLOCKED.value
    verification.basis = {
        'source_run_id': run.id,
        'source_dataset_id': source_dataset_id,
        'used_sessions': used_groups,
        'used_node_count': len(used_nodes),
        'score': score_detail,
        'independence_at_creation': report,
        'row_checksum': _checksum(rows),
        'graph_snapshot': graph.snapshot(),
    }
    session.commit()
    return verification_info(verification)


def get_score(session, score_id: int, actor: Any = None) -> dict[str, Any]:
    return verification_info(get_verification(session, score_id, actor))


def get_blind_score(session, score_id: int, actor: Any = None) -> dict[str, Any]:
    return get_score(session, score_id, actor)


def list_scores(session, actor: Any = None, source_run_id: int | None = None):
    return list_verifications(session, actor, source_run_id)


def evaluate_verification(session, verification: BlindVerification, graph: SessionGraph | None = None) -> dict[str, Any]:
    graph = graph or build_graph(session)
    run = session.get(Run, verification.source_run_id)
    used_nodes, _, _ = used_nodes_for_run(session, run)
    report = graph.independence_report(verification.target_nodes or [], used_nodes)
    now = utc_stamp()
    verification.independent = report['independent']
    verification.independence_report = report
    verification.updated_at = now

    if verification.status == BlindStatus.WITHDRAWN.value:
        # 已撤下是留档终态；后续交班对账只刷新证据，不能把它改写成 blocked。
        verification.independent = False
    elif verification.status == BlindStatus.SIGNED.value and not report['independent']:
        if not verification.signed_basis:
            verification.signed_basis = {}
        verification.status = BlindStatus.WITHDRAWN.value
        verification.withdrawn_at = now
        verification.withdraw_reason = '晚到记录把盲验场次间接连接到原运行拟合或带宽选择场次'
        archive = list(verification.archive or [])
        archive.append({
            'event': BlindStatus.WITHDRAWN.value,
            'at': now,
            'reason': verification.withdraw_reason,
            'signed_score': verification.signed_score if verification.signed_score is not None else verification.mean_log_density,
            'signed_basis': verification.signed_basis,
            'current_independence': report,
        })
        verification.archive = archive
    elif verification.status != BlindStatus.SIGNED.value:
        verification.status = BlindStatus.UNSIGNED.value if report['independent'] else BlindStatus.BLOCKED.value
    return report


def reconcile_all(session, source_run_id: int | None = None) -> list[int]:
    graph = build_graph(session)
    statement = select(BlindVerification).order_by(BlindVerification.id)
    if source_run_id is not None:
        statement = statement.where(BlindVerification.source_run_id == source_run_id)
    changed = []
    for verification in session.scalars(statement).all():
        old_status = verification.status
        evaluate_verification(session, verification, graph)
        if verification.status != old_status:
            changed.append(verification.id)
    return changed


def sign_verification(session, verification_id: int, payload: Any = None, actor: Any = None) -> dict[str, Any]:
    preview = session.get(BlindVerification, verification_id)
    if preview is None:
        raise LookupError('找不到盲验结果')
    if preview.status == BlindStatus.SIGNED.value:
        raise HTTPException(409, '该盲验结果已签发，不能重复签发')
    if preview.status == BlindStatus.WITHDRAWN.value:
        raise HTTPException(409, '该盲验结果已因失去独立性撤下，历史签发依据已留档')

    note = value_of(payload, 'note', 'sign_note', default='') or ''
    with OPERATION_LOCK, immediate_session_for(session) as tx:
        verification = tx.get(BlindVerification, verification_id, with_for_update=True)
        if verification is None:
            raise LookupError('找不到盲验结果')
        if verification.status == BlindStatus.SIGNED.value:
            raise HTTPException(409, '该盲验结果已签发，不能重复签发')

        report = evaluate_verification(tx, verification)
        if not report['independent']:
            tx.commit()
            raise HTTPException(409, '盲验场次与原运行拟合或带宽选择场次同源，不能签发')

        now = utc_stamp()
        score = verification.mean_log_density
        basis = {
            'signed_at': now,
            'note': note,
            'source_run_id': verification.source_run_id,
            'score': score,
            'score_detail': verification.score_detail,
            'independence': report,
            'creation_basis': verification.basis,
        }
        verification.status = BlindStatus.SIGNED.value
        verification.independent = True
        verification.signed_score = score
        verification.signed_basis = basis
        verification.signed_by = getattr(actor, 'id', None)
        verification.signed_at = now
        verification.sign_note = note
        archive = list(verification.archive or [])
        archive.append({'event': BlindStatus.SIGNED.value, **basis})
        verification.archive = archive
        tx.commit()

    session.expire_all()
    return verification_info(session.get(BlindVerification, verification_id))


def list_batches(session) -> list[dict[str, Any]]:
    rows = session.scalars(select(BlindBatch).order_by(BlindBatch.id.desc()).limit(200)).all()
    return [
        {'id': row.id, 'name': row.name, 'source_run_id': row.source_run_id,
         'row_count': len(row.rows or []), 'checksum': row.checksum, 'created_at': row.created_at}
        for row in rows
    ]


def add_supplement(session, payload: Any = None, batch_id: int | None = None, actor: Any = None,
                   rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    if rows is None:
        rows = coerce_blind_rows(payload)
    if not rows:
        raise ValueError('补录记录不能为空')

    target_batch_id = batch_id or value_of(payload, 'batch_id', 'id')
    with OPERATION_LOCK, immediate_session_for(session) as tx:
        if target_batch_id is not None:
            batch = tx.get(BlindBatch, int(target_batch_id), with_for_update=True)
            if batch is None:
                raise LookupError('找不到盲验批次')
            batch_rows = list(batch.rows or [])
            batch_rows.extend(rows)
            batch.rows = batch_rows
            batch.checksum = _checksum(batch_rows)
        else:
            batch = BlindBatch(
                name=value_of(payload, 'batch_name', 'name', 'label') if payload is not None else None,
                source_run_id=value_of(payload, 'source_run_id', 'run_id') if payload is not None else None,
                rows=rows,
                checksum=_checksum(rows),
                created_by=getattr(actor, 'id', None),
                created_at=utc_stamp(),
            )
            tx.add(batch)
            tx.flush()
            target_batch_id = batch.id

        withdrawn = reconcile_all(tx)
        tx.commit()
        result = {
            'batch_id': target_batch_id,
            'added_count': len(rows),
            'withdrawn_verification_ids': withdrawn,
            'reconciled_verification_ids': withdrawn,
        }
    session.expire_all()
    batch = session.get(BlindBatch, target_batch_id)
    result['batch'] = {
        'id': batch.id, 'name': batch.name, 'row_count': len(batch.rows or []),
        'checksum': batch.checksum, 'created_at': batch.created_at,
    }
    return result


def current_handover(session, source_run_id: int | None = None, actor: Any = None) -> list[dict[str, Any]]:
    # 用 IMMEDIATE 事务做最后一次对账：与补录/签发并发时，SQLite 写锁把
    # 交叉事务串行化，交班返回的一定是提交点上仍独立的已签结果。
    with OPERATION_LOCK, immediate_session_for(session) as tx:
        reconcile_all(tx, source_run_id)
        statement = select(BlindVerification).where(BlindVerification.status == BlindStatus.SIGNED.value)
        if source_run_id is not None:
            statement = statement.where(BlindVerification.source_run_id == source_run_id)
        items = [verification_info(v) for v in tx.scalars(statement.order_by(BlindVerification.id)).all()
                 if v.independent]
        tx.commit()
    return items


def create_handover(session, payload: Any = None, actor: Any = None) -> dict[str, Any]:
    source_run_id = value_of(payload, 'source_run_id', 'run_id')
    note = value_of(payload, 'note', default='')
    items = current_handover(session, int(source_run_id) if source_run_id is not None else None, actor)
    with OPERATION_LOCK, immediate_session_for(session) as tx:
        handover = BlindHandover(
            source_run_id=int(source_run_id) if source_run_id is not None else None,
            note=note,
            item_ids=[item['id'] for item in items],
            items=items,
            created_by=getattr(actor, 'id', None),
            created_at=utc_stamp(),
        )
        tx.add(handover)
        tx.commit()
        handover_id = handover.id
    session.expire_all()
    return {'id': handover_id, 'source_run_id': source_run_id, 'items': items,
            'item_ids': [item['id'] for item in items], 'count': len(items),
            'created_at': utc_stamp(), 'note': note}


def list_handovers(session, actor: Any = None) -> list[dict[str, Any]]:
    rows = session.scalars(select(BlindHandover).order_by(BlindHandover.id.desc()).limit(100)).all()
    return [handover_info(row) for row in rows]


def handover_info(row: BlindHandover) -> dict[str, Any]:
    return {
        'id': row.id, 'source_run_id': row.source_run_id, 'note': row.note,
        'item_ids': row.item_ids, 'items': row.items, 'count': len(row.item_ids or []),
        'withdrawn_item_ids': getattr(row, 'withdrawn_item_ids', []) or [],
        'created_at': row.created_at,
    }


def get_handover(session, handover_id: int, actor: Any = None) -> dict[str, Any]:
    row = session.get(BlindHandover, handover_id)
    if row is None:
        raise LookupError('找不到交班记录')
    # 交班快照也按当前独立性过滤；被撤下的编号留存在 withdrawn_item_ids。
    current = current_handover(session, row.source_run_id, actor)
    active_ids = {item['id'] for item in current}
    original_ids = list(row.item_ids or [])
    row.item_ids = [item_id for item_id in original_ids if item_id in active_ids]
    row.items = [item for item in (row.items or []) if item.get('id') in active_ids]
    withdrawn = list(getattr(row, 'withdrawn_item_ids', []) or [])
    withdrawn.extend(item_id for item_id in original_ids if item_id not in active_ids and item_id not in withdrawn)
    row.withdrawn_item_ids = withdrawn
    session.commit()
    return handover_info(row)


# 常见动词别名。
create_score = create_verification
create_blind_score = create_verification
evaluate_score = create_verification
sign_score = sign_verification
sign_blind_score = sign_verification
sign_off = sign_verification
add_late_records = add_supplement
add_late_record = add_supplement
append_records = add_supplement
record_supplement = add_supplement
backfill_records = add_supplement
supplement_records = add_supplement
build_handover = current_handover
handover = current_handover
list_handover = current_handover
active_scores = current_handover
independent_handovers = current_handover
list_independent_results = current_handover
register_late_records = add_supplement
register_supplement = add_supplement

# 纯内存协调器也从服务模块导出，方便测试按同一入口找到。
BlindService = BlindRegistry
BlindIndependenceService = BlindRegistry
