def build_dataloader(cfg, dataset_py="mpds"):
    """Single entry point for building the MPDS VLA training dataloader on branch 'zbh-unifolm-mpds'."""
    if dataset_py != "mpds":
        raise ValueError(
            f"Branch 'zbh-unifolm-mpds' only supports MPDS training (dataset_py='mpds'); got dataset_py={dataset_py!r}. "
            "Switch to branch 'zbh-unifolm-lerobot' for LeRobot datasets."
        )
    from .full_pipeline import build_full_pipeline_dataloader
    return build_full_pipeline_dataloader(cfg)
