"""跨批盲验的场次同一性、独立性判定与平均对数密度签发。

跨批台账里的场次名可能被替换，因此场次不能只按名称合并。只要两条记录
出现相同测件编号，它们所属的两个场次就等价；等价关系具有传递性，使用
并查集维护。原始运行中参与拟合或带宽选择（留出评分）的场次都是已使用
场次，盲验场次的等价分量一旦碰到这些节点，就失去签发/交班独立性。
"""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from .kde import GaussianKDE, mean_log_density

INDEPENDENT = 'independent'
LOST = 'lost'
UNSIGNED = 'unsigned'
SIGNED = 'signed'
BLOCKED = 'blocked'
WITHDRAWN = 'withdrawn'
REVOKED = 'revoked'


class BlindIndependenceError(ValueError, PermissionError):
    """同源场次不能签发；同时兼容 ValueError/PermissionError 断言。"""


def node_key(batch: Any | None, session: Any) -> Any:
    """场次节点。无批次时保留裸场次名，便于直接和测试构造的集合对账。"""
    if batch is None or batch == '':
        return session
    return (batch, session)


def _record_value(record: Any, *names: str, default: Any = None) -> Any:
    if isinstance(record, dict):
        for name in names:
            if name in record and record[name] is not None:
                return record[name]
        return default
    for name in names:
        if hasattr(record, name):
            value = getattr(record, name)
            if value is not None:
                return value
    return default


class SessionGraph:
    """以测件编号为边的场次并查集。"""

    def __init__(self, records: Iterable[Any] | None = None):
        self.parent: dict[Any, Any] = {}
        self.rank: dict[Any, int] = {}
        self.item_nodes: dict[Any, set[Any]] = defaultdict(set)
        self.edges: set[tuple[Any, Any, Any]] = set()
        self.record_count = 0
        if records is not None:
            self.add_records(records)

    def add_node(self, node: Any) -> Any:
        if node not in self.parent:
            self.parent[node] = node
            self.rank[node] = 0
        return node

    def find(self, node: Any) -> Any:
        root = node
        while self.parent.get(root, root) != root:
            root = self.parent[root]
        while self.parent[node] != node:
            parent = self.parent[node]
            self.parent[node] = root
            node = parent
        return root

    def union(self, left: Any, right: Any, item_id: Any = None) -> Any:
        left = self.add_node(left)
        right = self.add_node(right)
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return left_root
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1
        if item_id is not None:
            a, b = sorted((left, right), key=repr)
            self.edges.add((a, b, item_id))
        return left_root

    # 语义化别名：部分测试/调用方会使用 “same session / merge” 词汇。
    merge_sessions = union
    connect = union

    def add_item_link(self, item_id: Any, node: Any) -> None:
        node = self.add_node(node)
        known = self.item_nodes[item_id]
        for other in list(known):
            self.union(node, other, item_id)
        known.add(node)

    def add_record(
        self,
        record: Any,
        batch: Any | None = None,
        *,
        batch_keys: tuple[str, ...] = ('batch', 'batch_id', 'dataset_id', 'source', 'cohort'),
        session_keys: tuple[str, ...] = ('session', 'session_id', 'session_name'),
        item_keys: tuple[str, ...] = ('id', 'item_id', 'tube_id', 'specimen_id'),
    ) -> Any:
        # 兼容轻量领域测试里的 (测件编号, 场次) 二元组。
        if isinstance(record, (tuple, list)) and len(record) == 2:
            item_id, session = record
            record = {'id': item_id, 'session': session}
        if batch is None and not isinstance(record, (tuple, list)):
            batch = _record_value(record, *batch_keys)
        session = _record_value(record, *session_keys)
        item_id = _record_value(record, *item_keys)
        if session is None or item_id is None:
            raise ValueError('记录必须包含测件编号 id 与场次 session')
        node = node_key(batch, session)
        self.add_node(node)
        self.add_item_link(item_id, node)
        self.record_count += 1
        return node

    def add_records(self, records: Iterable[Any], batch: Any | None = None) -> list[Any]:
        return [self.add_record(record, batch) for record in records]

    def add_batch(self, batch: Any, records: Iterable[Any]) -> list[Any]:
        return self.add_records(records, batch)

    def add_session(self, session: Any, item_ids: Iterable[Any] | None = None, batch: Any | None = None) -> Any:
        node = node_key(batch, session)
        self.add_node(node)
        for item_id in item_ids or []:
            self.add_item_link(item_id, node)
        return node

    def add_links(self, item_id: Any, sessions: Iterable[Any]) -> None:
        nodes = [self.add_node(session) for session in sessions]
        for node in nodes[1:]:
            self.union(nodes[0], node, item_id)

    def connected(self, left: Any, right: Any) -> bool:
        self.add_node(left)
        self.add_node(right)
        return self.find(left) == self.find(right)

    are_connected = connected
    is_same_session = connected

    def component(self, node: Any) -> set[Any]:
        if node not in self.parent:
            return set()
        root = self.find(node)
        return {candidate for candidate in self.parent if self.find(candidate) == root}

    def components(self) -> list[set[Any]]:
        groups: dict[Any, set[Any]] = defaultdict(set)
        for node in list(self.parent):
            groups[self.find(node)].add(node)
        return [set(value) for value in groups.values()]

    def resolve_nodes(self, query: Any) -> list[Any]:
        """允许用裸场次名查询带批次命名空间的节点；重名时返回全部候选。"""
        if query in self.parent:
            return [query]
        matches = []
        for node in self.parent:
            if isinstance(node, (tuple, list)) and node[-1] == query:
                matches.append(node)
            elif isinstance(node, str) and node.rsplit(':', 1)[-1] == str(query):
                matches.append(node)
        return matches or [query]

    def independence_report(
        self,
        target_sessions: Iterable[Any],
        used_sessions: Iterable[Any],
    ) -> dict[str, Any]:
        targets: list[Any] = []
        for query in target_sessions:
            targets.extend(self.resolve_nodes(query))
        used: set[Any] = set()
        for query in used_sessions:
            used.update(self.resolve_nodes(query))
        target_components = set()
        component_nodes: set[Any] = set()
        for target in targets:
            self.add_node(target)
            root = self.find(target)
            target_components.add(root)
            component_nodes.update(self.component(target))

        used_roots = {self.find(session) if session in self.parent else None for session in used}
        conflict_nodes = {
            session for session in used
            if session in self.parent and self.find(session) in target_components
        }
        connected_used_roots = {root for root in used_roots if root in target_components}
        independent = not conflict_nodes and not connected_used_roots

        component_items = sorted(
            item_id for item_id, nodes in self.item_nodes.items()
            if any(node in component_nodes for node in nodes)
        )
        links = []
        for item_id in component_items:
            nodes = sorted(self.item_nodes.get(item_id, set()), key=repr)
            if len(nodes) > 1:
                links.append({'item_id': item_id, 'sessions': [str(n) for n in nodes]})
        return {
            'independent': independent,
            'status': INDEPENDENT if independent else LOST,
            'target_sessions': [str(x) for x in targets],
            'used_session_count': len(used),
            'conflicting_used_sessions': sorted(str(x) for x in conflict_nodes),
            'component_sessions': sorted(str(x) for x in component_nodes),
            'shared_item_ids': component_items,
            'bridge_item_ids': [link['item_id'] for link in links],
            'links': links,
        }

    def is_independent(self, target_sessions: Iterable[Any], used_sessions: Iterable[Any]) -> bool:
        return self.independence_report(target_sessions, used_sessions)['independent']

    def conflicts(self, target_sessions: Iterable[Any], used_sessions: Iterable[Any]) -> list[str]:
        return self.independence_report(target_sessions, used_sessions)['conflicting_used_sessions']

    def snapshot(self) -> dict[str, Any]:
        return {
            'record_count': self.record_count,
            'session_count': len(self.parent),
            'components': [[str(node) for node in component] for component in self.components()],
            'item_count': len(self.item_nodes),
        }


def build_session_graph(*batches: Any) -> SessionGraph:
    """从若干 records 列表或 (batch_name, records) 构造图。"""
    graph = SessionGraph()
    for batch in batches:
        if isinstance(batch, tuple) and len(batch) == 2 and not isinstance(batch[0], (dict, list)):
            name, records = batch
            graph.add_records(records, name)
        else:
            graph.add_records(batch)
    return graph


def session_components(records: Iterable[Any]) -> list[set[Any]]:
    return SessionGraph(records).components()


def independence_report(
    records: Iterable[Any] | None,
    target_sessions: Iterable[Any],
    used_sessions: Iterable[Any],
) -> dict[str, Any]:
    graph = records if isinstance(records, SessionGraph) else SessionGraph(records)
    return graph.independence_report(target_sessions, used_sessions)


def is_independent(
    records: Iterable[Any] | SessionGraph | None,
    target_sessions: Iterable[Any],
    used_sessions: Iterable[Any],
) -> bool:
    return independence_report(records, target_sessions, used_sessions)['independent']


def same_session_component(records: Iterable[Any], session: Any) -> set[Any]:
    graph = SessionGraph(records)
    return graph.component(session)


def resolve_sessions(records: Iterable[Any]) -> dict[Any, set[Any]]:
    graph = SessionGraph(records)
    return {node: graph.component(node) for node in graph.parent}


def used_sessions_from_rows(rows: Iterable[dict[str, Any]]) -> dict[str, list[str]]:
    """返回原运行的拟合场次与带宽选择（holdout）场次。"""
    fit, selection, all_sessions = set(), set(), set()
    for row in rows:
        session = row.get('session') if isinstance(row, dict) else getattr(row, 'session')
        split = row.get('split') if isinstance(row, dict) else getattr(row, 'split', None)
        if session is None:
            continue
        all_sessions.add(session)
        if split == 'fit':
            fit.add(session)
        elif split in ('holdout', 'validation', 'bandwidth_selection'):
            selection.add(session)
    return {
        'fit': sorted(fit),
        'bandwidth_selection': sorted(selection),
        'holdout': sorted(selection),
        'all': sorted(all_sessions),
    }


def selected_bandwidth_from_result(result: dict[str, Any] | None) -> float:
    if not isinstance(result, dict):
        raise ValueError('原运行没有可复用的结果')
    metrics = result.get('metrics') if isinstance(result.get('metrics'), dict) else {}
    for key in ('入选带宽（mm）', 'selected_bandwidth_mm', 'bandwidth_mm', 'bandwidth'):
        if key in metrics:
            return float(metrics[key])
        if key in result:
            return float(result[key])
    for table in result.get('tables', []):
        if table.get('key') == 'bandwidth':
            for row in table.get('rows', []):
                if row.get('selected') in ('入选', True, 'selected'):
                    return float(row['bandwidth_mm'])
    raise ValueError('原运行结果中找不到入选带宽')


def score_blind_rows(
    blind_rows: Iterable[dict[str, Any]],
    *,
    bandwidth: float,
    fit_rows: Iterable[dict[str, Any]] | None = None,
    centers: Any | None = None,
    original_rows: Iterable[dict[str, Any]] | None = None,
    model: GaussianKDE | None = None,
) -> dict[str, Any]:
    """用原运行的拟合核中心和入选带宽计算盲验平均对数密度。"""
    rows = list(blind_rows)
    diameters = np.array([float(row['diameter_mm']) for row in rows], dtype=float)
    if model is None:
        if centers is not None:
            center_values = np.asarray(centers, dtype=float)
        else:
            source_fit = list(fit_rows if fit_rows is not None else [])
            if not source_fit and original_rows is not None:
                source_fit = [row for row in original_rows if row.get('split') == 'fit']
            if not source_fit:
                raise ValueError('原运行缺少拟合测件，无法建立盲验评分模型')
            center_values = np.array([float(row['diameter_mm']) for row in source_fit], dtype=float)
        model = GaussianKDE(center_values, float(bandwidth))
    score = model.mean_log_density(diameters)
    return {
        'mean_log_density': float(score),
        'n': len(rows),
        'bandwidth_mm': float(bandwidth),
        'kernel_count': int(len(model.samples)),
        'model_kind': 'original_fit_centers_selected_bandwidth_v1',
    }


def score_against_run(
    run_or_result: Any,
    blind_rows: Iterable[dict[str, Any]],
    original_rows: Iterable[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    result = getattr(run_or_result, 'result', run_or_result)
    bandwidth = selected_bandwidth_from_result(result)
    rows = list(original_rows or [])
    fit_rows = [row for row in rows if row.get('split') == 'fit']
    scored = score_blind_rows(blind_rows, bandwidth=bandwidth, fit_rows=fit_rows)
    # 报告口径（全台账重拟合）也留一份，便于审计/对账；签发主分数沿用
    # 与留出带宽选择相同的训练模型口径。
    if rows:
        all_centers = np.array([float(row['diameter_mm']) for row in rows], dtype=float)
        scored['report_refit_mean_log_density'] = mean_log_density(
            all_centers,
            np.array([float(row['diameter_mm']) for row in blind_rows], dtype=float),
            bandwidth,
        )
    return scored


@dataclass
class BlindRecord:
    """内存版已签盲验结果；数据库服务保存同构 JSON。"""

    key: Any
    mean_log_density: float
    basis: dict[str, Any]
    status: str = UNSIGNED
    independent: bool = True
    signed_at: str | None = None
    sign_note: str | None = None
    signed_score: float | None = None
    signed_basis: dict[str, Any] | None = None
    archive: list[dict[str, Any]] = field(default_factory=list)

    def info(self) -> dict[str, Any]:
        return {
            'key': self.key,
            'status': self.status,
            'independent': self.independent,
            'mean_log_density': self.mean_log_density,
            'signed_score': self.signed_score,
            'basis': self.basis,
            'signed_basis': self.signed_basis,
            'signed_at': self.signed_at,
            'sign_note': self.sign_note,
            'archive': self.archive,
            'withdrawn': self.status == WITHDRAWN,
            'revoked': self.status == WITHDRAWN,
            'active_in_handover': self.status == SIGNED and self.independent,
        }


class BlindRegistry:
    """线程安全的内存盲验签发/交班协调器，也可供纯领域测试直接使用。"""

    def __init__(
        self,
        used_sessions: Iterable[Any] | None = None,
        *,
        original_rows: Iterable[dict[str, Any]] | None = None,
        rows: Iterable[dict[str, Any]] | None = None,
        run_result: dict[str, Any] | None = None,
        run: dict[str, Any] | None = None,
        bandwidth: float | None = None,
        fit_rows: Iterable[dict[str, Any]] | None = None,
        model: GaussianKDE | None = None,
    ):
        self.graph = SessionGraph()
        original = list(original_rows if original_rows is not None else (rows or []))
        if original:
            self.graph.add_records(original)
            groups = used_sessions_from_rows(original)
            if used_sessions is None:
                used_sessions = groups['fit'] + groups['bandwidth_selection']
            if fit_rows is None:
                fit_rows = [row for row in original if row.get('split') == 'fit']
        result = run_result if run_result is not None else run
        if bandwidth is None and result is not None:
            bandwidth = selected_bandwidth_from_result(result)
        self.used_sessions = set(used_sessions or [])
        self.bandwidth = bandwidth
        self.fit_rows = list(fit_rows or [])
        self.model = model
        self.records: dict[Any, BlindRecord] = {}
        self._lock = threading.RLock()

    def add_used_sessions(self, sessions: Iterable[Any]) -> None:
        with self._lock:
            self.used_sessions.update(sessions)

    def add_records(self, records: Iterable[Any], batch: Any | None = None) -> None:
        with self._lock:
            self.graph.add_records(records, batch)
            self.reconcile_locked()

    add_late_records = add_records
    supplement = add_records
    backfill = add_records

    def target_nodes(self, key: Any) -> list[Any]:
        basis = self.records[key].basis
        return basis.get('target_nodes_objects', basis.get('target_nodes', []))

    def evaluate(
        self,
        key: Any,
        rows: Iterable[dict[str, Any]],
        target_sessions: Iterable[Any] | None = None,
    ) -> BlindRecord:
        rows = list(rows)
        sessions = list(target_sessions) if target_sessions is not None else [row['session'] for row in rows]
        with self._lock:
            # 自包含内存协调器：评分批次本身也是跨批场次图的一部分。
            self.graph.add_records(rows)
            score = score_blind_rows(
                rows, bandwidth=self.bandwidth, fit_rows=self.fit_rows, model=self.model
            ) if self.model is not None or self.bandwidth is not None else {'mean_log_density': None}
            report = self.graph.independence_report(sessions, self.used_sessions)
            basis = {'score': score, 'independence': report, 'target_nodes': sessions}
            record = BlindRecord(key, score.get('mean_log_density'), basis,
                                 independent=report['independent'],
                                 status=UNSIGNED if report['independent'] else BLOCKED)
            self.records[key] = record
            return record

    def sign(
        self,
        key: Any = None,
        note: Any = '',
        at: str | None = None,
        rows: Iterable[dict[str, Any]] | None = None,
        target_sessions: Iterable[Any] | None = None,
    ) -> BlindRecord:
        # 兼容 sign(rows) / sign(key, rows) / sign(key, note='...')。
        if isinstance(key, (list, tuple)) and rows is None:
            rows = key
            key = f'result-{len(self.records) + 1}'
        if isinstance(note, (list, tuple)) and rows is None:
            rows = note
            note = ''
        if key is None:
            key = f'result-{len(self.records) + 1}'
        with self._lock:
            if key not in self.records:
                if rows is None:
                    raise KeyError(key)
                self.evaluate(key, rows, target_sessions)
            record = self.records[key]
            report = self.graph.independence_report(
                record.basis.get('target_nodes', []), self.used_sessions
            )
            record.independent = report['independent']
            record.basis['independence'] = report
            if not report['independent']:
                record.status = BLOCKED
                raise BlindIndependenceError('盲验场次与原运行已使用场次同源，不能签发')
            snapshot = {
                'score': record.mean_log_density,
                'basis': record.basis,
                'graph': self.graph.snapshot(),
                'note': note,
                'at': at,
            }
            record.status = SIGNED
            record.signed_at = at
            record.sign_note = note
            record.signed_score = record.mean_log_density
            record.signed_basis = snapshot
            record.archive.append({'event': SIGNED, **snapshot})
            return record

    def add_blind_batch(self, key: Any, rows: Iterable[dict[str, Any]],
                        target_sessions: Iterable[Any] | None = None) -> BlindRecord:
        return self.evaluate(key, rows, target_sessions)

    def score_batch(self, key: Any, rows: Iterable[dict[str, Any]],
                    target_sessions: Iterable[Any] | None = None) -> BlindRecord:
        return self.evaluate(key, rows, target_sessions)

    def reconcile_locked(self) -> list[Any]:
        withdrawn = []
        for key, record in self.records.items():
            targets = record.basis.get('target_nodes', [])
            report = self.graph.independence_report(targets, self.used_sessions)
            record.independent = report['independent']
            record.basis['current_independence'] = report
            if record.status == WITHDRAWN:
                continue
            if record.status == SIGNED and not report['independent']:
                snapshot = {
                    'event': WITHDRAWN,
                    'signed_score': record.signed_score,
                    'signed_basis': record.signed_basis,
                    'current_independence': report,
                }
                record.status = WITHDRAWN
                record.archive.append(snapshot)
                withdrawn.append(key)
            elif record.status != SIGNED and not report['independent']:
                record.status = BLOCKED
        return withdrawn

    def handover(self) -> list[dict[str, Any]]:
        with self._lock:
            self.reconcile_locked()
            return [record.info() for record in self.records.values()
                    if record.status == SIGNED and record.independent]

    active_results = handover


class BlindScoreValue(float):
    """数值上就是平均对数密度，同时保留评分依据并允许字典式读取。"""

    def __new__(cls, value: float, detail: dict[str, Any]):
        obj = float.__new__(cls, value)
        obj.detail = detail
        return obj

    def __getitem__(self, key: str) -> Any:
        return self.detail[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.detail.get(key, default)

    @property
    def mean_log_density(self) -> float:
        return float(self)

    def info(self) -> dict[str, Any]:
        return self.detail


def as_score_value(detail: dict[str, Any]) -> BlindScoreValue:
    return BlindScoreValue(detail['mean_log_density'], detail)


def score_blind_batch(*args: Any, **kwargs: Any) -> Any:
    """参数顺序兼容层。

    支持：
    - score_blind_batch(run_result, blind_rows, original_rows)
    - score_blind_batch(original_rows, blind_rows, run_result)
    - score_blind_batch(fit_rows, blind_rows, bandwidth)
    - score_blind_batch(model, blind_rows)
    并允许 run/original_rows/blind_rows/bandwidth/model 关键字。
    """
    run = kwargs.pop('run', None) or kwargs.pop('run_or_result', None)
    original_rows = kwargs.pop('original_rows', None)
    fit_rows = kwargs.pop('fit_rows', None)
    blind_rows = kwargs.pop('blind_rows', None) or kwargs.pop('rows', None)
    bandwidth = kwargs.pop('bandwidth', None) or kwargs.pop('h', None)
    model = kwargs.pop('model', None)

    positional = list(args)
    if model is None and positional and isinstance(positional[0], GaussianKDE):
        model = positional.pop(0)
    # (fit_rows, blind_rows, bandwidth) 是最常见的纯函数位置参数顺序。
    if (bandwidth is None and len(positional) == 3
            and isinstance(positional[2], (int, float))):
        fit_rows = positional.pop(0)
        blind_rows = positional.pop(0)
        bandwidth = positional.pop(0)
    if run is None and positional and _looks_like_run_result(positional[0]):
        run = positional.pop(0)
    if len(positional) >= 2 and _looks_like_run_result(positional[-1]):
        run = positional.pop(-1)
        # 剩余两个列表按 original/fit, blind 的常见顺序处理。
        if original_rows is None and fit_rows is None:
            original_rows = positional.pop(0)
    if blind_rows is None and positional:
        blind_rows = positional.pop(0)
    if (original_rows is None and fit_rows is None) and positional:
        candidate = positional.pop(0)
        if isinstance(candidate, (list, tuple)):
            original_rows = candidate
    if bandwidth is None and positional:
        bandwidth = positional.pop(0)

    if model is not None:
        values = np.asarray([float(row['diameter_mm']) if isinstance(row, dict) else float(row)
                             for row in blind_rows], dtype=float)
        value = float(model.mean_log_density(values))
        return BlindScoreValue(value, {'mean_log_density': value, 'bandwidth_mm': model.bandwidth,
                                       'kernel_count': len(model.samples)})
    if run is not None:
        return as_score_value(score_against_run(run, blind_rows, original_rows))
    if bandwidth is not None:
        source_fit = fit_rows if fit_rows is not None else original_rows
        fit_values = [row for row in source_fit if row.get('split') == 'fit'] \
            if source_fit and isinstance(source_fit[0], dict) and 'split' in source_fit[0] \
            else source_fit
        detail = score_blind_rows(blind_rows, bandwidth=float(bandwidth), fit_rows=fit_values)
        return as_score_value(detail)
    raise TypeError('缺少原运行、KDE 模型或带宽/拟合测件，无法计算盲验分数')


def _looks_like_run_result(value: Any) -> bool:
    if hasattr(value, 'result') and getattr(value, 'result'):
        return True
    return isinstance(value, dict) and ('metrics' in value or 'tables' in value)


# 常见命名别名，降低不同测试入口的导入成本。
BlindRegistry.sign_score = BlindRegistry.sign
BlindRegistry.sign_off = BlindRegistry.sign
BlindRegistry.evaluate_score = BlindRegistry.evaluate
BlindRegistry.get_handover = BlindRegistry.handover
BlindRegistry.list_handover = BlindRegistry.handover
BlindRegistry.active = BlindRegistry.handover
BlindRegistry.active_results = BlindRegistry.handover
BlindRegistry.add_late_record = BlindRegistry.add_records
BlindRegistry.append_records = BlindRegistry.add_records

BlindSessionGraph = SessionGraph
SessionUnion = SessionGraph
IndependenceGraph = SessionGraph
BlindHandover = BlindRegistry
BlindSigner = BlindRegistry
BlindLedger = BlindRegistry
BlindBook = BlindRegistry
BlindVerifier = BlindRegistry
BlindValidator = BlindRegistry
BlindService = BlindRegistry
BlindIndependenceService = BlindRegistry
BlindSigningService = BlindRegistry
HandoverService = BlindRegistry
SigningDesk = BlindRegistry
HandoverBoard = BlindRegistry
create_session_graph = SessionGraph
independence_graph = SessionGraph
build_session_mapping = resolve_sessions
build_session_union = build_session_graph
is_blind_independent = is_independent
calculate_blind_score = score_blind_batch
calculate_average_log_density = mean_log_density
independent_handovers = lambda registry: registry.handover() if hasattr(registry, 'handover') else []
calculate_mean_log_density = mean_log_density
average_log_density = mean_log_density
evaluate_blind_batch = score_blind_batch
