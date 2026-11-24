"""Native post-merger selection with aligned MRoPE, labels and DeepStack taps."""
from contextvars import ContextVar

from .operations import OperationComparison
from omnispeed.fixed_mask.runtime import _call, make_layout


class QwenProjectorComparison(OperationComparison):
    def __init__(self, model, method, config, backbone):
        config = dict(config)
        if method == "hiprune":
            config.setdefault("object_layer", max(1, round(9 * len(model.model.visual.blocks) / 24)))
        super().__init__(model, method, config, backbone)
        self.is_projector = True
        self.source = ContextVar(f"comparison_vision_{id(self)}", default=None)

    def prepare_source_inputs(self, call):
        import torch
        grid = call.get("image_grid_thw")
        if grid is None or len(grid) != 1 or int(grid[0, 0]) != 1:
            raise ValueError("Qwen projector comparisons require one image grid")
        state = {"grid": grid, "attention": {}}
        if self.method in {"cdpruner", "eadp"}:
            from .llava import instruction_ids
            ids = call["input_ids"].clone()
            config = self.model.config
            for value in (config.image_token_id, config.vision_start_token_id, config.vision_end_token_id):
                ids[ids == value] = -200
            selected = instruction_ids(ids, call.get("attention_mask"), call.get("labels"))
            state["text"] = self.decoder.embed_tokens(selected)
        self.source.set(state)

    def install_vision_capture(self):
        if self.method not in {"hiprune", "dop"}:
            return
        blocks = self.model.model.visual.blocks
        if not -len(blocks) <= self.config["vision_layer"] < len(blocks):
            raise ValueError("HiPrune deep attention layer exceeds this vision encoder's depth")
        indices = {self.config["vision_layer"] % len(blocks)}
        if self.method == "hiprune":
            indices.add(self.config["object_layer"] - 1)
        if any(index >= len(blocks) for index in indices):
            raise ValueError("HiPrune layer policy exceeds this vision encoder's depth")
        for index in indices:
            self.install_attention_capture(blocks[index].attn, index)
        if self.method == "dop":
            # The selected native vision layer supplies similarity features;
            # group its spatial patches in the same order as the merger.
            block = blocks[self.config["vision_layer"] % len(blocks)]
            original = block.forward
            def capture(_block, *args, **kwargs):
                output = original(*args, **kwargs)
                visual = self.model.model.visual
                features = output.detach().reshape(-1, visual.spatial_merge_size ** 2 * output.shape[-1])
                if self.backbone == "qwen25_vl":
                    order, _ = visual.get_window_index(self.source.get()["grid"])
                    features = features.index_select(0, order.argsort().to(features.device))
                self.source.get()["features"] = features
                return output
            self.patch(block, "forward", capture)

    def install_attention_capture(self, attention, index):
        original = attention.forward
        def forward(module, *args, **kwargs):
            import torch
            from omnispeed.backbones._vision_attention import apply_vision_rotary, streaming_vision_attention
            call = _call(original, args, kwargs)
            hidden = call["hidden_states"]
            with torch.no_grad():
                qkv = module.qkv(hidden).reshape(len(hidden), 3, module.num_heads, -1)
                q, k = apply_vision_rotary(qkv[:, 0], qkv[:, 1], call["position_embeddings"])
                counts = (call["cu_seqlens"][1:] - call["cu_seqlens"][:-1]).tolist()
                received = []
                for query, key, value in zip(q.split(counts), k.split(counts), qkv[:, 2].split(counts)):
                    _, scores = streaming_vision_attention(query, key, value, scaling=module.scaling,
                        token_sizes=None, capture_mean_received=True)
                    received.append(scores * len(query) / len(hidden))
                scores = torch.cat(received)
                visual = self.model.model.visual
                scores = scores.reshape(-1, visual.spatial_merge_size ** 2).mean(-1)
                if self.backbone == "qwen25_vl":
                    window_order, _ = visual.get_window_index(self.source.get()["grid"])
                    scores = scores.index_select(0, window_order.argsort().to(scores.device))
                self.source.get()["attention"][index] = scores[None]
            return original(*args, **kwargs)
        self.patch(attention, "forward", forward)

    def prepare_qwen_embeddings(self, call, hidden):
        import torch
        from omnispeed.backbones.image_training import compact_ignored_labels
        layout = self.incoming.get()
        source = self.source.get()
        visual_ids = layout.vision[0].nonzero(as_tuple=True)[0]
        features = hidden[0].index_select(0, visual_ids)
        merge = self.model.model.visual.spatial_merge_size
        height, width = (int(x) // merge for x in source["grid"][0, 1:])
        if height * width != len(features):
            raise ValueError("Qwen image placeholders and post-merger grid disagree")
        if self.method in {"cdpruner", "dppruner"}:
            from .cdpruner import select_cdpruner_tokens
            _, selected, stats = select_cdpruner_tokens(features[None], source.get("text"), cfg=self.config)
        elif self.method == "eadp":
            from .eadp import select_eadp_indices
            selected, stats = select_eadp_indices(features[None], source["text"],
                patches_per_side=width, grid_height=height, cfg=self.config)
        elif self.method == "dop":
            from omnispeed.compressors.image.vispruner import select_vispruner_indices
            depth = len(self.model.model.visual.blocks)
            selected = [select_vispruner_indices(source["features"],
                source["attention"][self.config["vision_layer"] % depth][0],
                min(self.config["tokens_per_crop"], len(features)),
                important_ratio=self.config["important_ratio"], removal_step=self.config["removal_step"]).sort().values]
            stats = {"token_reducer": "vispruner", "attention_source": "native_vision_mean_received"}
        else:
            from .hiprune import select_hiprune_indices
            attention = source["attention"]
            depth = len(self.model.model.visual.blocks)
            selected, stats = select_hiprune_indices(attention[self.config["object_layer"] - 1],
                attention[self.config["vision_layer"] % depth], tokens_per_crop=self.config["tokens_per_crop"],
                alpha=self.config["alpha"], patches_per_side=width, grid_height=height)
        local = selected[0].to(hidden.device)
        keep = ~layout.vision[0].clone()
        keep[visual_ids.index_select(0, local)] = True
        indices = keep.nonzero(as_tuple=True)[0]
        labels = self.labels.get()
        if labels is not None:
            self.labels.set(compact_ignored_labels(labels, indices, source_length=hidden.shape[1], operation=self.method))
        positions = call["position_ids"].index_select(-1, indices)
        rotary = positions[1:] if positions.shape[0] == 4 else positions
        physical = torch.arange(len(indices), device=positions.device).view(1, 1, -1)
        call["position_ids"] = torch.cat((physical, rotary), dim=0)
        call["inputs_embeds"] = hidden.index_select(1, indices)
        call["input_ids"] = None
        updated = layout.select(indices)
        self.incoming.set(updated)
        call["attention_mask"] = updated.valid
        if "visual_pos_masks" in call:
            call["visual_pos_masks"] = updated.vision
        if call.get("deepstack_visual_embeds") is not None:
            call["deepstack_visual_embeds"] = [branch.index_select(0, local.to(branch.device)) for branch in call["deepstack_visual_embeds"]]
        self.model.model.rope_deltas = self.model.model.rope_deltas + hidden.shape[1] - len(indices)
        self.last_selection = {"source_count": len(features), "result_count": len(local),
            "native_grid": [height, width], "selected_indices": local.tolist(), **stats}
        return call["inputs_embeds"]

    def runtime_metadata(self):
        return {**super().runtime_metadata(), "selection": getattr(self, "last_selection", None),
            "layout_delta_records": [self.last_selection] if hasattr(self, "last_selection") else [],
            "adaptation": "native_rectangular_post_merger_grid", "position_policy": "sparse_mrope"}

    def clear_diagnostic_records(self):
        super().clear_diagnostic_records()
        if hasattr(self, "last_selection"):
            del self.last_selection
