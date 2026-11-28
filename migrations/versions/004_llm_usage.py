"""create the LLM usage ledger

Revision ID: 004_llm_usage
Revises: 003_sessions
Create Date: 2026-11-27

The phase-three plan reserved the name 002_usage; the ledger landed after 003_sessions,
so it takes the next number instead of reordering an applied chain.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = '004_llm_usage'
down_revision: Union[str, None] = '003_sessions'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'llm_usage',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('session_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('model', sa.String(128), nullable=False),
        sa.Column('status', sa.String(16), nullable=False),
        sa.Column('input_tokens', sa.Integer(), nullable=True),
        sa.Column('output_tokens', sa.Integer(), nullable=True),
        sa.Column('cost', sa.Float(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_llm_usage_session_id', 'llm_usage', ['session_id'], unique=False)
    op.create_index('ix_llm_usage_created_at', 'llm_usage', ['created_at'], unique=False)


def downgrade() -> None:
    op.drop_index('ix_llm_usage_created_at', table_name='llm_usage')
    op.drop_index('ix_llm_usage_session_id', table_name='llm_usage')
    op.drop_table('llm_usage')
