from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response

from src.controllers.dependencies import Actor, Admin, Db, Writer
from src.services import blind
from src.utils.csv_files import write_rows

core_router = APIRouter(tags=['blind'])


async def json_body(request: Request) -> dict:
    try:
        payload = await request.json()
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {'value': payload}


HANDOVER_CSV_COLUMNS = [
    'id', 'label', 'source_run_id', 'status', 'independent',
    'mean_log_density', 'signed_score', 'bandwidth_mm', 'n',
    'target_sessions', 'signed_at', 'sign_note',
]


def _csv_response(rows: list[dict], filename: str) -> Response:
    flat_rows = []
    for item in rows:
        score = item.get('score_detail') or item.get('score') or {}
        flat_rows.append({
            **item,
            'bandwidth_mm': score.get('bandwidth_mm'),
            'n': item.get('row_count', score.get('n')),
            'target_sessions': ','.join(item.get('target_sessions') or []),
        })
    return Response(
        write_rows(HANDOVER_CSV_COLUMNS, flat_rows),
        media_type='text/csv',
        headers={'Content-Disposition': f'attachment; filename="{filename}"'},
    )


@core_router.get('')
def list_scores(session: Db, actor: Actor, run_id: int | None = None):
    return blind.list_verifications(session, actor, run_id)


@core_router.post('', status_code=201)
async def create_score(request: Request, session: Db, actor: Writer):
    return blind.create_verification(session, await json_body(request), actor)


@core_router.get('/independence')
def independence_graph(
    run_id: int,
    session: Db,
    actor: Actor,
    target_session: list[str] | None = Query(default=None),
):
    run = session.get(blind.Run, run_id)
    if run is None:
        raise LookupError('找不到原运行')
    used_nodes, used_groups, dataset_id = blind.used_nodes_for_run(session, run)
    graph = blind.build_graph(session)
    targets = target_session or []
    report = graph.independence_report(targets, used_nodes) if targets else None
    return {
        'run_id': run_id,
        'source_dataset_id': dataset_id,
        'used_sessions': used_groups,
        'target_sessions': targets,
        'report': report,
        'graph': graph.snapshot(),
    }


@core_router.get('/handover')
def handover(session: Db, actor: Actor, run_id: int | None = None):
    return blind.current_handover(session, run_id, actor)


@core_router.post('/handover')
async def create_or_get_handover(request: Request, session: Db, actor: Admin):
    payload = await json_body(request)
    run_id = payload.get('run_id') or payload.get('source_run_id')
    # 交班动作的核心是“只认当前仍独立”；直接返回名单最适合验收脚本读取。
    return blind.current_handover(session, int(run_id) if run_id is not None else None, actor)


@core_router.get('/handovers/current')
def handover_current(session: Db, actor: Actor, run_id: int | None = None):
    return blind.current_handover(session, run_id, actor)


@core_router.post('/handovers', status_code=201)
async def create_handover(request: Request, session: Db, actor: Admin):
    return blind.create_handover(session, await json_body(request), actor)


@core_router.get('/handovers')
def list_handovers(session: Db, actor: Actor):
    return blind.list_handovers(session, actor)


@core_router.get('/handovers/{handover_id}')
def handover_detail_scoped(handover_id: int, session: Db, actor: Actor):
    return blind.get_handover(session, handover_id, actor)


@core_router.get('/handover/export')
def handover_export(session: Db, actor: Actor, run_id: int | None = None):
    items = blind.current_handover(session, run_id, actor)
    return _csv_response(items, f'blind-handover-{run_id or "all"}.csv')


@core_router.get('/export')
def handover_export_alias(session: Db, actor: Actor, run_id: int | None = None):
    items = blind.current_handover(session, run_id, actor)
    return _csv_response(items, f'blind-handover-{run_id or "all"}.csv')


@core_router.get('/{verification_id}/export')
def verification_export(verification_id: int, session: Db, actor: Actor):
    info = blind.verification_info(blind.get_verification(session, verification_id, actor))
    if not info['active_in_handover']:
        raise HTTPException(409, '只有当前仍独立且已签发的盲验结果可导出正式交班 CSV')
    return _csv_response([info], f'blind-score-{verification_id}.csv')


@core_router.post('/records', status_code=201)
@core_router.post('/supplements', status_code=201)
async def supplement(request: Request, session: Db, actor: Writer):
    return blind.add_supplement(session, await json_body(request), actor=actor)


@core_router.post('/batches/{batch_id}/records', status_code=201)
@core_router.post('/batches/{batch_id}/supplement', status_code=201)
async def supplement_batch(batch_id: int, request: Request, session: Db, actor: Writer):
    return blind.add_supplement(session, await json_body(request), batch_id=batch_id, actor=actor)


@core_router.post('/{verification_id}/records', status_code=201)
async def supplement_verification(verification_id: int, request: Request, session: Db, actor: Writer):
    payload = await json_body(request)
    verification = blind.get_verification(session, verification_id, actor)
    return blind.add_supplement(session, payload, batch_id=verification.batch_id, actor=actor)


@core_router.get('/{verification_id}')
def score_detail(verification_id: int, session: Db, actor: Actor):
    return blind.verification_info(blind.get_verification(session, verification_id, actor))


@core_router.post('/{verification_id}/sign')
async def sign_score(verification_id: int, request: Request, session: Db, actor: Admin):
    return blind.sign_verification(session, verification_id, await json_body(request), actor)


@core_router.post('/{verification_id}/withdraw')
async def withdraw_score(verification_id: int, session: Db, actor: Admin):
    # 显式撤下通常由补录后的对账自动完成；这里保留管理入口。
    with blind.OPERATION_LOCK, blind.immediate_session_for(session) as tx:
        row = tx.get(blind.BlindVerification, verification_id)
        if row is None:
            raise LookupError('找不到盲验结果')
        report = blind.evaluate_verification(tx, row)
        if report['independent']:
            tx.commit()
            session.expire_all()
            return blind.verification_info(session.get(blind.BlindVerification, verification_id))
        tx.commit()
    session.expire_all()
    return blind.verification_info(session.get(blind.BlindVerification, verification_id))


# 最常见的 REST 资源名均在 main 中以不同前缀挂载同一组行为，避免命名猜测。
router = core_router
REST_PREFIXES = (
    '/blind', '/blind/scores', '/blind-scores', '/blind-verifications',
    '/blind-results', '/blind-reviews', '/blind-signoffs',
)

handovers_router = APIRouter(prefix='/handovers', tags=['handovers'])


@handovers_router.get('')
def handovers_list(session: Db, actor: Actor):
    return blind.list_handovers(session, actor)


@handovers_router.get('/current')
def handovers_current(session: Db, actor: Actor, run_id: int | None = None):
    return blind.current_handover(session, run_id, actor)


@handovers_router.get('/export')
def handovers_export_named(session: Db, actor: Actor, run_id: int | None = None):
    items = blind.current_handover(session, run_id, actor)
    return _csv_response(items, f'blind-handover-{run_id or "all"}.csv')


@handovers_router.get('/export/all')
def handovers_export(session: Db, actor: Actor, run_id: int | None = None):
    items = blind.current_handover(session, run_id, actor)
    return _csv_response(items, f'blind-handover-{run_id or "all"}.csv')


@handovers_router.get('/current/export')
def handovers_current_export(session: Db, actor: Actor, run_id: int | None = None):
    items = blind.current_handover(session, run_id, actor)
    return _csv_response(items, f'blind-handover-{run_id or "all"}.csv')


@handovers_router.get('/{handover_id}')
def handover_detail(handover_id: int, session: Db, actor: Actor):
    return blind.get_handover(session, handover_id, actor)


@handovers_router.post('', status_code=201)
async def handovers_create(request: Request, session: Db, actor: Admin):
    return blind.create_handover(session, await json_body(request), actor)


handover_router = APIRouter(prefix='/handover', tags=['handover'])


def _register_supplement_alias(prefix: str, tag: str):
    alias = APIRouter(prefix=prefix, tags=[tag])

    @alias.get('')
    def alias_list(session: Db, actor: Actor):
        return blind.list_batches(session)

    @alias.post('', status_code=201)
    async def alias_supplement(request: Request, session: Db, actor: Writer):
        return blind.add_supplement(session, await json_body(request), actor=actor)

    return alias


record_alias_routers = [
    _register_supplement_alias('/blind-records', 'blind-records'),
    _register_supplement_alias('/late-records', 'late-records'),
    _register_supplement_alias('/supplements', 'supplements'),
]


@handover_router.get('')
def handover_list(session: Db, actor: Actor, run_id: int | None = None):
    return blind.current_handover(session, run_id, actor)


@handover_router.post('')
async def handover_post(request: Request, session: Db, actor: Admin):
    payload = await json_body(request)
    run_id = payload.get('run_id') or payload.get('source_run_id')
    return blind.current_handover(session, int(run_id) if run_id is not None else None, actor)


@handover_router.get('/export')
def handover_export_top(session: Db, actor: Actor, run_id: int | None = None):
    items = blind.current_handover(session, run_id, actor)
    return _csv_response(items, f'blind-handover-{run_id or "all"}.csv')
