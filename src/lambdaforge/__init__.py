"""LambdaForge — General-purpose computational research framework."""

from typing import TYPE_CHECKING

from lambdaforge.LambdaForgeVersion import LambdaForgeVersion
from lambdaforge.LazyExports import LazyExports

if TYPE_CHECKING:
    from lambdaforge.api.client import LambdaForgeAPI
    from lambdaforge.work.Work import Work

LazyExports.install(
    __name__,
    {
        "Work": ("lambdaforge.work.Work", "Work"),
        "LambdaForgeAPI": ("lambdaforge.api.client", "LambdaForgeAPI"),
    },
)

__version__ = LambdaForgeVersion.CURRENT
__all__ = ["LambdaForgeAPI", "Work", "__version__"]
