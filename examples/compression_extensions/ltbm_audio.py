"""An independently named method that reuses LTBM and its real rule consumers."""

from omnispeed.compressors.contracts import CompressionContractRegistry
from omnispeed.compressors.extensions import register_method
from omnispeed.compressors.projector_level.local_temporal_bipartite_merging import (
    LocalTemporalBipartiteProjectorStrategy,
)


def register(registry: CompressionContractRegistry) -> None:
    register_method(
        registry,
        algorithm="researcher_ltbm_audio",
        reuse_bindings=["local_temporal_bipartite_merging_audio.audio.qwen25_omni"],
        strategy_factory=LocalTemporalBipartiteProjectorStrategy,
        supported_rules=("grouper", "aggregator"),
    )
