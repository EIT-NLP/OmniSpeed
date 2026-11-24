"""Register implemented comparison methods without promoting unverified bindings."""
from functools import partial


def comparison_kernel(method, *args, **kwargs):
    from importlib import import_module
    module, function = {
        "cdpruner": ("cdpruner", "select_cdpruner_tokens"),
        "dppruner": ("cdpruner", "select_cdpruner_tokens"),
        "eadp": ("eadp", "select_eadp_indices"),
        "hiprune": ("hiprune", "select_hiprune_indices"),
    }[method]
    return getattr(import_module("." + module, __package__), function)(*args, **kwargs)


def create_executor(*, model, stage, binding, execution_phase, **kwargs):
    if binding.backbone != "llava_onevision":
        from .qwen_projector import QwenProjectorComparison
        return QwenProjectorComparison(model, stage.algorithm, stage.config, binding.backbone)
    from .llava import LlavaProjectorComparison
    return LlavaProjectorComparison(model, stage, binding, execution_phase)


def create_operation_executor(*, model, stage, binding, runtime=None, **kwargs):
    if stage.algorithm == "dop" and stage.config.get("token_reducer", "vispruner") == "vispruner" and binding.backbone != "llava_onevision":
        from .qwen_projector import QwenProjectorComparison
        return QwenProjectorComparison(model, "dop", stage.config, binding.backbone)
    from .operations import OperationComparison
    return OperationComparison(model, stage.algorithm, stage.config, binding.backbone,
        checkpoint_path=getattr(runtime, "model_path_or_id", None))


def operation_kernel(*args, **kwargs):
    from .operations import OperationComparison
    return OperationComparison(*args, **kwargs)


def create_decoder_executor(*, stage, binding, contract_projection=None, **kwargs):
    from omnispeed.compressors.multimodal_registry import builtin_multimodal_compression_contracts
    from omnispeed.pipeline.v2_validation import validate_v2_stage_contract
    from omnispeed.backbones.llava_onevision.image_compression import create_llava_onevision_image_compression_executor
    from omnispeed.backbones.qwen25_vl.image_compression import create_qwen25_vl_image_compression_executor
    from omnispeed.backbones.qwen3_vl.compression_adapter import create_qwen3_vl_image_compression_executor
    if contract_projection is None:
        contract_projection = validate_v2_stage_contract(stage,
            registry=builtin_multimodal_compression_contracts(), backbone_name=binding.backbone)
    factory = {"llava_onevision": create_llava_onevision_image_compression_executor,
        "qwen25_vl": create_qwen25_vl_image_compression_executor,
        "qwen3_vl": create_qwen3_vl_image_compression_executor}[binding.backbone]
    native = factory(stage=stage, binding=binding,
        contract_projection=contract_projection, **kwargs)
    if stage.algorithm == "core_matching":
        from .native_decoder import CoreMatchingActivation
        model = kwargs["model"]
        decoder = model.get_model() if binding.backbone == "llava_onevision" else model.model.language_model
        return CoreMatchingActivation(native, decoder)
    return native


def vlm_pruner_kernel(*args, **kwargs):
    from .vlm_pruner import build_vlm_pruner_plan
    return build_vlm_pruner_plan(*args, **kwargs)


def register_comparison_contracts(registry):
    from omnispeed.compressors.contracts import (
        AlgorithmDescriptor, ModalityVariantDescriptor, BackbonePlacementBinding, BindingTarget,
        TokenUnit,
    )
    from omnispeed.core.vocabulary import (
        CompressionMethod, Placement, TokenOperation, Modality, ExecutionPhase,
        ModalityCouplingPolicy,
    )
    from omnispeed.core.support import SupportUnit, SupportUnitId

    image = frozenset({Modality.IMAGE})
    for method in ("cdpruner", "dppruner", "eadp", "hiprune"):
        registry.register_algorithm(AlgorithmDescriptor(
            name=method, version="ov-source-port-v1", method=CompressionMethod.TOKEN_COMPRESSION,
            kernel=partial(comparison_kernel, method),
            supported_placements=frozenset({Placement.PROJECTOR_LEVEL}),
            operations=frozenset({TokenOperation.DROP}),
            metadata={"paper_implementation_alignment": "native_anyres_unpad_adaptation"},
        ))
        registry.register_variant(ModalityVariantDescriptor(
            name=f"{method}.image", algorithm=method, target_modalities=image,
            coupling_policy=ModalityCouplingPolicy.INDEPENDENT, token_unit=TokenUnit.FEATURE_TOKEN,
            config_defaults={},
        ))
        backbone = "llava_onevision"
        name = f"{method}.image.{backbone}"
        registry.register_binding(BackbonePlacementBinding(
            name=name, backbone=backbone, variant=f"{method}.image",
            targets=(BindingTarget(name="projector_selection", placement=Placement.PROJECTOR_LEVEL,
                target_site="post_anyres_pack_pre_llm_splice", target_modalities=image,
                required_handles=frozenset({"vision_projector", "llm"})),),
            supported_phases=frozenset({ExecutionPhase.FORWARD, ExecutionPhase.GENERATE}), executor_factory=create_executor,
            legalizer="llava_onevision.native_anyres_unpad", exclusive_runtime_slot="image_comparison",
            conflicts=frozenset(b.name for b in registry.bindings() if b.backbone == backbone),
            metadata={"image_only": True, "single_image_only": True},
        ))
        registry.extend_support(SupportUnit(identity=SupportUnitId(
            algorithm=method, variant=f"{method}.image", backbone=backbone,
            target_modality=Modality.IMAGE, phase=phase), binding=name)
            for phase in (ExecutionPhase.FORWARD, ExecutionPhase.GENERATE))

    from omnispeed.core.vocabulary import OperationKind
    for method in ("dop", "shortv", "redundancy_lens", "yopo", "structural_pruning",
                   "short_lvlm", "adallava", "adallava_l", "adallava_h", "skip_vision"):
        registry.register_algorithm(AlgorithmDescriptor(
            name=method, version="ov-source-port-v1", method=CompressionMethod.OPERATION_COMPRESSION,
            kernel=operation_kernel, supported_placements=frozenset({Placement.LLM_LEVEL}),
            operations=frozenset({OperationKind.SKIP, OperationKind.MASK}),
            metadata={"physical_acceleration_verified": False},
        ))
        registry.register_variant(ModalityVariantDescriptor(
            name=f"{method}.image", algorithm=method, target_modalities=image,
            coupling_policy=ModalityCouplingPolicy.INDEPENDENT, token_unit=None))
        backbone = "llava_onevision"
        name = f"{method}.image.{backbone}"
        registry.register_binding(BackbonePlacementBinding(
            name=name, backbone=backbone, variant=f"{method}.image",
            targets=(BindingTarget(name="decoder_operations", placement=Placement.LLM_LEVEL,
                target_site="llm", target_modalities=image, required_handles=frozenset({"llm"})),),
            supported_phases=frozenset({ExecutionPhase.PREPARE}),
            executor_factory=create_operation_executor, legalizer="comparison.native_decoder_layout",
            exclusive_runtime_slot="image_comparison", executor_family="llm_operation",
            conflicts=frozenset(b.name for b in registry.bindings() if b.backbone == backbone),
            metadata={"image_only": True, "single_image_only": True},
        ))
        registry.extend_support([SupportUnit(identity=SupportUnitId(
            algorithm=method, variant=f"{method}.image", backbone=backbone,
            target_modality=Modality.IMAGE, phase=ExecutionPhase.PREPARE), binding=name)])

    from .decoder import VLMPrunerMethod, CoreMatchingMethod, TwigVLMMethod
    for strategy in (VLMPrunerMethod, CoreMatchingMethod, TwigVLMMethod):
        method = strategy.algorithm
        registry.register_algorithm(AlgorithmDescriptor(name=method, version="ov-source-port-v1",
            method=CompressionMethod.TOKEN_COMPRESSION, kernel=strategy,
            supported_placements=frozenset({Placement.LLM_LEVEL}),
            operations=frozenset({TokenOperation.DROP, TokenOperation.MERGE})))
        registry.register_variant(ModalityVariantDescriptor(name=f"{method}.image", algorithm=method,
            target_modalities=image, coupling_policy=ModalityCouplingPolicy.INDEPENDENT,
            token_unit=TokenUnit.LLM_TOKEN))
        backbone = "llava_onevision"
        name = f"{method}.image.{backbone}"
        registry.register_binding(BackbonePlacementBinding(name=name, backbone=backbone,
            variant=f"{method}.image", targets=(BindingTarget(name="decoder_selection",
                placement=Placement.LLM_LEVEL, target_site=strategy.target_site,
                target_modalities=image, required_handles=frozenset({"llm"})),),
            supported_phases=frozenset({ExecutionPhase.FORWARD, ExecutionPhase.GENERATE}),
            executor_factory=create_decoder_executor, strategy_factory=strategy,
            legalizer="llava_onevision.shared_decoder_lifecycle", exclusive_runtime_slot="image_comparison",
            conflicts=frozenset(b.name for b in registry.bindings() if b.backbone == backbone)))
        registry.extend_support(SupportUnit(identity=SupportUnitId(algorithm=method,
            variant=f"{method}.image", backbone=backbone, target_modality=Modality.IMAGE,
            phase=phase), binding=name) for phase in (ExecutionPhase.FORWARD, ExecutionPhase.GENERATE))

    from dataclasses import replace
    for source in tuple(registry.bindings()):
        if source.backbone != "llava_onevision" or source.exclusive_runtime_slot != "image_comparison":
            continue
        for backbone in ("qwen25_vl", "qwen3_vl"):
            method = source.variant.split(".")[0]
            name = f"{method}.image.{backbone}"
            targets = source.targets
            phases = source.supported_phases
            if source.executor_factory is create_executor:
                targets = tuple(replace(target, target_site="post_vision_merger_pre_llm_scatter" if backbone == "qwen25_vl" else "post_visual_merger_with_deepstack") for target in targets)
                phases = frozenset({ExecutionPhase.FORWARD, ExecutionPhase.GENERATE})
            registry.register_binding(replace(source, name=name, backbone=backbone, targets=targets,
                supported_phases=phases,
                legalizer=f"{backbone}.native_comparison_layout",
                conflicts=frozenset(b.name for b in registry.bindings() if b.backbone == backbone)))
            registry.extend_support(SupportUnit(identity=SupportUnitId(algorithm=method,
                variant=source.variant, backbone=backbone, target_modality=Modality.IMAGE,
                phase=phase), binding=name) for phase in phases)
