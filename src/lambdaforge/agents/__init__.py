"""Optional agent integration; importing this package loads no MCP SDK or model."""

from lambdaforge.agents.approvals import ApprovalService
from lambdaforge.agents.embeddings import EmbeddingConfig, register_encoder, register_local_model
from lambdaforge.agents.errors import AgentOperationError
from lambdaforge.agents.integration import IntegrationService
from lambdaforge.agents.knowledge import KnowledgeService
from lambdaforge.agents.knowledge_backup import KnowledgeBackup
from lambdaforge.agents.scope import ProjectScope
from lambdaforge.agents.services import AgentServices

__all__ = [
    "ApprovalService",
    "AgentOperationError",
    "KnowledgeBackup",
    "EmbeddingConfig",
    "register_encoder",
    "register_local_model",
    "AgentServices",
    "IntegrationService",
    "KnowledgeService",
    "ProjectScope",
]
