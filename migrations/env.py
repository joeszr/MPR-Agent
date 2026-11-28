"""Alembic environment for the jobs schema."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from rf_copilot.agent import models as agent_models  # noqa: F401  (register agent tables)
from rf_copilot.config.settings import Settings
from rf_copilot.db.base import Base
from rf_copilot.jobs import models as job_models  # noqa: F401  (register the jobs table)
from rf_copilot.llm import usage as llm_usage  # noqa: F401  (register the usage ledger)

config = context.config
if config.config_file_name is not None and config.attributes.get('configure_logger', True):
    fileConfig(config.config_file_name)

target_metadata = Base.metadata

# LangGraph's PostgresSaver.setup() creates and migrates its own tables at runtime
# (checkpoints, checkpoint_blobs, checkpoint_writes, checkpoint_migrations). They are not in
# our metadata, so without this filter `alembic check` fails and autogenerate would emit
# drop_table for the agent's session state.
_EXTERNALLY_MANAGED_TABLES = frozenset({
    'checkpoints', 'checkpoint_blobs', 'checkpoint_writes', 'checkpoint_migrations'})


def include_object(obj, name, type_, reflected, compare_to):
    if type_ == 'table' and reflected and compare_to is None and name in _EXTERNALLY_MANAGED_TABLES:
        return False
    return True


def _database_url() -> str:
    return config.get_main_option('sqlalchemy.url') or Settings().database_url


def run_migrations_offline() -> None:
    context.configure(url=_database_url(), target_metadata=target_metadata,
                      literal_binds=True, compare_type=True, include_object=include_object)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    section = config.get_section(config.config_ini_section, {})
    section['sqlalchemy.url'] = _database_url()
    connectable = engine_from_config(section, prefix='sqlalchemy.', poolclass=pool.NullPool)
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata,
                          compare_type=True, include_object=include_object)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
