_CURRENT_WORKER_MODULES = frozenset({"src.research_pipeline.workers.streaming", "src.research_pipeline.workers.shared_state_oracle", "src.research_pipeline.workers.optix_cross"})


def worker_entrypoint(recorded_module: str) -> str:
    if recorded_module not in _CURRENT_WORKER_MODULES:
        raise ValueError(f"Unsupported worker module identity: {recorded_module}")

    return recorded_module
