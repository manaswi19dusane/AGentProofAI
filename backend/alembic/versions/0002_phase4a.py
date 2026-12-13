"""Persist support operations and agent records

Revision ID: 0002_phase4a
Revises: 0001_legacy
"""

from alembic import op
import sqlalchemy as sa


revision = '0002_phase4a'
down_revision = '0001_legacy'
branch_labels = None
depends_on = None


def upgrade():
    op.create_table('customers',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='RESTRICT'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('user_id')
    )
    op.create_table('security_audit_events',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('actor_id', sa.Integer(), nullable=True),
        sa.Column('action', sa.String(length=80), nullable=False),
        sa.Column('outcome', sa.String(length=40), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['actor_id'], ['users.id'], ondelete='RESTRICT'),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_security_audit_events_action'), 'security_audit_events', ['action'], unique=False)
    op.create_index(op.f('ix_security_audit_events_actor_id'), 'security_audit_events', ['actor_id'], unique=False)
    op.create_table('conversations',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('customer_id', sa.String(length=36), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['customer_id'], ['customers.id'], ondelete='RESTRICT'),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_conversations_customer_id'), 'conversations', ['customer_id'], unique=False)
    op.create_table('orders',
        sa.Column('id', sa.String(length=16), nullable=False),
        sa.Column('customer_id', sa.String(length=36), nullable=False),
        sa.Column('status', sa.Enum('shipped', 'delivered', 'delayed', 'cancelled', name='orderstatus', native_enum=False, create_constraint=True), nullable=False),
        sa.Column('payment_status', sa.Enum('captured', 'uncaptured', name='paymentstatus', native_enum=False, create_constraint=True), nullable=False),
        sa.Column('amount', sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column('currency', sa.String(length=3), nullable=False),
        sa.Column('estimated_delivery', sa.Date(), nullable=True),
        sa.Column('delivered_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('cancelled_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('accepted_return', sa.Boolean(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.CheckConstraint('amount >= 0', name='order_amount_nonnegative'),
        sa.ForeignKeyConstraint(['customer_id'], ['customers.id'], ondelete='RESTRICT'),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_orders_customer_id'), 'orders', ['customer_id'], unique=False)
    op.create_table('agent_traces',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('request_id', sa.Uuid(), nullable=False),
        sa.Column('conversation_id', sa.Uuid(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['conversation_id'], ['conversations.id'], ondelete='RESTRICT'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('request_id')
    )
    op.create_index(op.f('ix_agent_traces_conversation_id'), 'agent_traces', ['conversation_id'], unique=False)
    op.create_table('conversation_messages',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('conversation_id', sa.Uuid(), nullable=False),
        sa.Column('role', sa.Enum('user', 'assistant', name='messagerole', native_enum=False, create_constraint=True), nullable=False),
        sa.Column('content', sa.Text(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['conversation_id'], ['conversations.id'], ondelete='RESTRICT'),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_messages_conversation_id_id', 'conversation_messages', ['conversation_id', 'id'], unique=False)
    op.create_table('refunds',
        sa.Column('id', sa.String(length=16), nullable=False),
        sa.Column('order_id', sa.String(length=16), nullable=False),
        sa.Column('status', sa.Enum('pending', 'completed', 'approved_simulated', 'ineligible', 'rejected', name='refundstatus', native_enum=False, create_constraint=True), nullable=False),
        sa.Column('amount', sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column('currency', sa.String(length=3), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.CheckConstraint('amount >= 0', name='refund_amount_nonnegative'),
        sa.ForeignKeyConstraint(['order_id'], ['orders.id'], ondelete='RESTRICT'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('order_id')
    )
    op.create_table('approval_requests',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('refund_id', sa.String(length=16), nullable=False),
        sa.Column('conversation_id', sa.Uuid(), nullable=True),
        sa.Column('requested_by', sa.Integer(), nullable=False),
        sa.Column('reviewed_by', sa.Integer(), nullable=True),
        sa.Column('status', sa.Enum('pending', 'approved', 'rejected', name='approvalstatus', native_enum=False, create_constraint=True), server_default='pending', nullable=False),
        sa.Column('expires_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('reviewed_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['conversation_id'], ['conversations.id'], ondelete='RESTRICT'),
        sa.ForeignKeyConstraint(['refund_id'], ['refunds.id'], ondelete='RESTRICT'),
        sa.ForeignKeyConstraint(['requested_by'], ['users.id'], ondelete='RESTRICT'),
        sa.ForeignKeyConstraint(['reviewed_by'], ['users.id'], ondelete='RESTRICT'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('refund_id', name='uq_approval_refund')
    )
    op.create_index('ix_approval_queue', 'approval_requests', ['status', 'expires_at'], unique=False)
    op.create_index(op.f('ix_approval_requests_conversation_id'), 'approval_requests', ['conversation_id'], unique=False)
    op.create_table('trace_events',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('trace_id', sa.Uuid(), nullable=False),
        sa.Column('sequence', sa.Integer(), nullable=False),
        sa.Column('parent_event_id', sa.Uuid(), nullable=True),
        sa.Column('node_name', sa.String(length=80), nullable=False),
        sa.Column('event_type', sa.String(length=80), nullable=False),
        sa.Column('timestamp', sa.DateTime(timezone=True), nullable=False),
        sa.Column('duration_ms', sa.Float(), nullable=False),
        sa.Column('status', sa.String(length=40), nullable=False),
        sa.Column('sanitized_metadata', sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(['parent_event_id'], ['trace_events.id'], ondelete='RESTRICT'),
        sa.ForeignKeyConstraint(['trace_id'], ['agent_traces.id'], ondelete='RESTRICT'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('trace_id', 'sequence', name='uq_trace_event_sequence')
    )
    op.add_column('tickets', sa.Column('reference', sa.String(length=20), nullable=True))
    op.add_column('tickets', sa.Column('customer_id', sa.String(length=36), nullable=True))
    op.add_column('tickets', sa.Column('assigned_to', sa.Integer(), nullable=True))
    op.add_column('tickets', sa.Column('status', sa.Enum('open', 'escalated', 'resolved', name='ticketstatus', native_enum=False, create_constraint=True), server_default='open', nullable=False))
    op.add_column('tickets', sa.Column('priority', sa.Enum('normal', 'high', name='priority', native_enum=False, create_constraint=True), server_default='normal', nullable=False))
    op.add_column('tickets', sa.Column('idempotency_key', sa.String(length=64), nullable=True))
    op.add_column('tickets', sa.Column('handoff', sa.JSON(none_as_null=True), nullable=True))
    op.create_index('ix_tickets_assigned_to_id', 'tickets', ['assigned_to', 'id'], unique=False)
    op.create_index('ix_tickets_customer_id_id', 'tickets', ['customer_id', 'id'], unique=False)
    op.create_unique_constraint('uq_ticket_customer_key', 'tickets', ['customer_id', 'idempotency_key'])
    op.create_unique_constraint('uq_tickets_reference', 'tickets', ['reference'])
    op.create_foreign_key('fk_tickets_customer_id', 'tickets', 'customers', ['customer_id'], ['id'], ondelete='RESTRICT')
    op.create_foreign_key('fk_tickets_assigned_to', 'tickets', 'users', ['assigned_to'], ['id'], ondelete='RESTRICT')
    op.add_column('users', sa.Column('role', sa.Enum('customer', 'support_agent', 'reviewer', 'admin', name='role', native_enum=False, create_constraint=True), server_default='customer', nullable=False))
    op.add_column('users', sa.Column('is_active', sa.Boolean(), server_default=sa.text('true'), nullable=False))

    op.execute("INSERT INTO customers (id, user_id) SELECT 'CUS-L' || CAST(id AS varchar), id FROM users")


def downgrade():
    # Drop only empty Phase 4A tables and fully derivable legacy customer links.
    tables = ("trace_events", "approval_requests", "refunds", "conversation_messages",
              "agent_traces", "orders", "conversations", "security_audit_events")
    connection = op.get_bind()
    op.execute("LOCK TABLE users, tickets, customers, " + ", ".join(tables) + " IN ACCESS EXCLUSIVE MODE")
    checks = [f"SELECT 1 FROM {table}" for table in tables]
    checks.extend((
        "SELECT 1 FROM customers WHERE id <> 'CUS-L' || CAST(user_id AS varchar)",
        "SELECT 1 FROM users WHERE role <> 'customer' OR NOT is_active OR hashed_password LIKE '$argon2%'",
        "SELECT 1 FROM tickets WHERE customer_id IS NOT NULL OR assigned_to IS NOT NULL "
        "OR reference IS NOT NULL OR idempotency_key IS NOT NULL OR handoff IS NOT NULL "
        "OR status <> 'open' OR priority <> 'normal'",
    ))
    if any(connection.scalar(sa.text(f"SELECT EXISTS ({query})")) for query in checks):
        raise RuntimeError("Downgrade would discard Phase 4A data or account state. Keep the database at head.")

    op.drop_column('users', 'is_active')
    op.drop_column('users', 'role')
    op.drop_constraint('fk_tickets_customer_id', 'tickets', type_='foreignkey')
    op.drop_constraint('fk_tickets_assigned_to', 'tickets', type_='foreignkey')
    op.drop_constraint('uq_tickets_reference', 'tickets', type_='unique')
    op.drop_constraint('uq_ticket_customer_key', 'tickets', type_='unique')
    op.drop_index('ix_tickets_customer_id_id', table_name='tickets')
    op.drop_index('ix_tickets_assigned_to_id', table_name='tickets')
    op.drop_column('tickets', 'handoff')
    op.drop_column('tickets', 'idempotency_key')
    op.drop_column('tickets', 'priority')
    op.drop_column('tickets', 'status')
    op.drop_column('tickets', 'assigned_to')
    op.drop_column('tickets', 'customer_id')
    op.drop_column('tickets', 'reference')
    op.drop_table('trace_events')
    op.drop_index(op.f('ix_approval_requests_conversation_id'), table_name='approval_requests')
    op.drop_index('ix_approval_queue', table_name='approval_requests')
    op.drop_table('approval_requests')
    op.drop_table('refunds')
    op.drop_index('ix_messages_conversation_id_id', table_name='conversation_messages')
    op.drop_table('conversation_messages')
    op.drop_index(op.f('ix_agent_traces_conversation_id'), table_name='agent_traces')
    op.drop_table('agent_traces')
    op.drop_index(op.f('ix_orders_customer_id'), table_name='orders')
    op.drop_table('orders')
    op.drop_index(op.f('ix_conversations_customer_id'), table_name='conversations')
    op.drop_table('conversations')
    op.drop_index(op.f('ix_security_audit_events_actor_id'), table_name='security_audit_events')
    op.drop_index(op.f('ix_security_audit_events_action'), table_name='security_audit_events')
    op.drop_table('security_audit_events')
    op.drop_table('customers')
