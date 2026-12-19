"""Provider-neutral local control plane for clusters and persistent jobs."""

from lambdaforge.LazyExports import LazyExports

_DOCTOR_NAMES = ("Doctor", "DoctorCheck", "DoctorReport")
_ARCHIVE_NAMES = ("ArchivePlan", "ArchiveStatus")
_JOB_NAMES = ("JobGroup", "JobHandle", "JobRecord", "JobState")
_PYTHON_RUNTIME_NAMES = (
    "NoCompatiblePythonRuntimeError",
    "PythonRuntime",
    "PythonRuntimePolicy",
    "PythonRuntimeRequirements",
)
_NATIVE_ENVIRONMENT_NAMES = (
    "NativeEnvironmentError",
    "NativeEnvironmentPlan",
    "NativeEnvironmentPlanner",
    "NativeEnvironmentSpecification",
)
_NAMES = (
    "ArchivePolicy",
    "ClusterAuthentication",
    "ClusterBootstrapResult",
    "ClusterCatalog",
    "ClusterProfile",
    "ClusterService",
    "ClusterStoragePolicy",
    "CommandResult",
    "ControlPlane",
    "ControlPlaneFactory",
    "CredentialProvider",
    "CredentialService",
    "CudaCompatibilityResolver",
    "EnvironmentCredentialProvider",
    "EnvironmentIdentity",
    "EnvironmentProvider",
    "ExecutionBundle",
    "ExecutionBundleBuilder",
    "ExecutionProfile",
    "ExistingEnvironmentProvider",
    "InteractiveCredentialProvider",
    "JobGroupStore",
    "JobService",
    "JobStore",
    "LocalTransport",
    "ManagedEnvironmentProvider",
    "MultiClusterSubmissionService",
    "MonitorService",
    "OperationalHealth",
    "OperationalIncidents",
    "OverviewService",
    "PasswordSshTransport",
    "PreparedEnvironment",
    "ProcessIdentity",
    "ProcessScheduler",
    "ProcessSupervisor",
    "ProjectWheelBuilder",
    "ResourceService",
    "ResourceSnapshot",
    "Scheduler",
    "SchedulerCapabilities",
    "SchedulerCommand",
    "SchedulerSubmission",
    "SecretRedactor",
    "SlurmClusterResourceProbe",
    "SlurmProfile",
    "SlurmResourceMapping",
    "SlurmScheduler",
    "SshConnectionPolicy",
    "SshTransport",
    "StorageGcPlan",
    "StorageReport",
    "StorageService",
    "StudyExportService",
    "StudyExtensionService",
    "SubmissionService",
    "SystemKeyringCredentialProvider",
    "TorchInstallationPlan",
    "TorchInstallationPolicy",
    "Transport",
)

_TLS_NAMES = ("TlsTrust", "TlsTrustResolver")

LazyExports.install(
    __name__,
    {
        **{name: ("lambdaforge.controlplane.JobArchiveService", name) for name in _ARCHIVE_NAMES},
        **{name: ("lambdaforge.controlplane.Doctor", name) for name in _DOCTOR_NAMES},
        **{name: ("lambdaforge.controlplane.jobs", name) for name in _JOB_NAMES},
        **{
            name: ("lambdaforge.controlplane.python_runtime", name)
            for name in _PYTHON_RUNTIME_NAMES
        },
        **{
            name: ("lambdaforge.controlplane.NativeEnvironment", name)
            for name in _NATIVE_ENVIRONMENT_NAMES
        },
        "MicromambaArtifactStore": (
            "lambdaforge.controlplane.MicromambaArtifactStore",
            "MicromambaArtifactStore",
        ),
        "PythonRuntimeResolver": (
            "lambdaforge.controlplane.PythonRuntimeResolver",
            "PythonRuntimeResolver",
        ),
        **{name: ("lambdaforge.controlplane.TlsTrust", name) for name in _TLS_NAMES},
        **{name: (f"lambdaforge.controlplane.{name}", name) for name in _NAMES},
    },
)

__all__ = [
    *_ARCHIVE_NAMES,
    *_DOCTOR_NAMES,
    *_JOB_NAMES,
    "MicromambaArtifactStore",
    "PythonRuntimeResolver",
    *_PYTHON_RUNTIME_NAMES,
    *_NATIVE_ENVIRONMENT_NAMES,
    *_TLS_NAMES,
    *_NAMES,
]
