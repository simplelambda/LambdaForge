"""Structured events, resource monitoring and profiler adapters."""

from lambdaforge.LazyExports import LazyExports

LazyExports.install(
    __name__,
    {
        "EventLogger": ("lambdaforge.observability.EventLogger", "EventLogger"),
        "ProfilerAdapter": ("lambdaforge.observability.ProfilerAdapter", "ProfilerAdapter"),
        "ResourceMonitor": ("lambdaforge.observability.ResourceMonitor", "ResourceMonitor"),
        "TorchProfilerAdapter": (
            "lambdaforge.observability.TorchProfilerAdapter",
            "TorchProfilerAdapter",
        ),
    },
)

__all__ = ["EventLogger", "ProfilerAdapter", "ResourceMonitor", "TorchProfilerAdapter"]
