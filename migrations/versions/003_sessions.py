"""create agent sessions and tool invocations

Revision ID: 003_sessions
Revises: 001_jobs
Create Date: 2026-11-05

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = '003_sessions'
down_revision: Union[str, None] = '001_jobs'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'agent_sessions',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('tools_used', sa.Integer(), server_default=sa.text('0'), nullable=False),
        sa.Column('experiments_submitted', sa.Integer(), server_default=sa.text('0'),
                  nullable=False),
        sa.Column('active_request', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('lease_until', sa.DateTime(timezone=True), nullable=True),
        sa.Column('lease_token', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'),
                  nullable=False),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_table(
        'tool_invocations',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('session_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('name', sa.String(64), nullable=False),
        sa.Column('args_hash', sa.CHAR(64), nullable=False),
        sa.Column('status', sa.String(16), nullable=False),
        sa.Column('result_ref', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('request_key', sa.String(64), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'),
                  nullable=False),
        sa.ForeignKeyConstraint(['session_id'], ['agent_sessions.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_tool_invocations_session_id', 'tool_invocations', ['session_id'],
                    unique=False)
    op.create_index('ix_tool_invocations_request_key', 'tool_invocations', ['request_key'],
                    unique=False)


def downgrade() -> None:
    op.drop_index('ix_tool_invocations_request_key', table_name='tool_invocations')
    op.drop_index('ix_tool_invocations_session_id', table_name='tool_invocations')
    op.drop_table('tool_invocations')
    op.drop_table('agent_sessions')
