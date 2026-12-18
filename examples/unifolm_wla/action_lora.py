"""Action-only LoRA for the MPDS full pipeline and its dense inference runtime."""
import json

import torch
from safetensors.torch import load_file, save_file

from unifolm_wla.training.trainer_utils.trainer_tools import TrainerUtils


class ActionLoRA:
    """Expose fresh dense weights to Runtime without merging into the live training model."""

    def __init__(self, model, config):
        action = config.get("action_model", {})
        if not action.get("enabled") or config.get("qwen_vl_interface", {}).get("enabled"):
            raise ValueError("MPDS LoRA requires action_model.enabled only.")
        if action.get("bias", "none") != "none":
            raise ValueError("Adapter-only training requires bias: none.")
        targets = action.get("target_modules")
        if not targets or isinstance(targets, str):
            raise ValueError("Specify a list of Action Expert target_modules.")
        layers = dict(model.action_model.model.named_modules())
        for target in targets:
            matches = [m for n, m in layers.items() if n == target or n.endswith("." + target)]
            if not matches or not all(isinstance(m, torch.nn.Linear) for m in matches):
                raise ValueError(f"Expected Action Expert linear layers for {target!r}.")

        self.model = model
        model.requires_grad_(False)
        TrainerUtils.apply_lora_adapters(model, config)
        self.scales = {name: layer.scaling["default"] for name, layer in model.named_modules()
                       if name.startswith("action_model.model.") and hasattr(layer, "lora_A")}
        self.keys = {f"{name}.lora_{side}.default.weight" for name in self.scales for side in "AB"}
        self.check_trainable()

    def check_trainable(self):
        actual = {n for n, p in self.model.named_parameters() if p.requires_grad}
        if not self.keys or actual != self.keys:
            raise RuntimeError(f"Unexpected trainable or frozen parameters: {actual ^ self.keys}")

    @torch.no_grad()
    def state_dict(self, state=None):
        # ZeRO-2 replicates parameters. Only allocate new storage for adapted matrices.
        state = self.model.state_dict() if state is None else state
        dense = dict(state)
        for name, scale in self.scales.items():
            weight = dense.pop(name + ".base_layer.weight")
            a = dense.pop(name + ".lora_A.default.weight")
            b = dense.pop(name + ".lora_B.default.weight")
            with torch.autocast(weight.device.type, enabled=False):
                merged = torch.addmm(weight.float(), b.float(), a.float(), alpha=scale)
            dense[name + ".weight"] = merged.to(weight.dtype)
            if name + ".base_layer.bias" in dense:
                dense[name + ".bias"] = dense.pop(name + ".base_layer.bias")
        return dense

    def export(self, folder, state):
        adapter = {k: state[k].detach().cpu().contiguous() for k in self.keys}
        save_file(adapter, str(folder / "adapter.safetensors"))
        return self.state_dict(state)

    def load_adapter(self, path):
        """Load an adapter onto the matching original dense base, before ZeRO setup."""
        tensors = load_file(str(path))
        if set(tensors) != self.keys:
            raise ValueError(f"Adapter keys do not match: {set(tensors) ^ self.keys}")
        self.model.load_state_dict(tensors, strict=False)


def check_resume(folder, lora_config):
    progress = json.loads((folder / "progress.json").read_text())
    if progress.get("lora") != lora_config:
        raise ValueError("Resume requires the same LoRA settings as the training checkpoint.")
    return progress
