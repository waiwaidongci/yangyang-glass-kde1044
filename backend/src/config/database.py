from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from .settings import DATABASE_URL


class Base(DeclarativeBase):
    pass


engine = create_engine(DATABASE_URL, pool_pre_ping=True)
Session = sessionmaker(bind=engine, expire_on_commit=False)

# 签发与晚到补录需要“先锁后读”。SQLite 下使用 IMMEDIATE 事务在开启时
# 即取得写锁，避免两个事务都在旧快照上判断独立性后互相覆盖。
if engine.dialect.name == 'sqlite':
    immediate_engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True,
        connect_args={'timeout': 30, 'isolation_level': 'IMMEDIATE'},
    )
else:
    immediate_engine = engine
ImmediateSession = sessionmaker(bind=immediate_engine, expire_on_commit=False)


@event.listens_for(engine, 'connect')
@event.listens_for(immediate_engine, 'connect')
def configure_sqlite(connection, _):
    if engine.dialect.name == 'sqlite':
        connection.execute('PRAGMA foreign_keys = ON')


def session_scope():
    with Session() as session:
        yield session
