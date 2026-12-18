"""Run from the repo root with .venv/bin/python -m scripts.test_action_lora."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import Mock

import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file
from torch import nn
from torch.utils.checkpoint import checkpoint

from examples.unifolm_wla.action_lora import ActionLoRA, check_resume
from examples.unifolm_wla.train_full_pipeline import save_checkpoint
from unifolm_wla.model.modules.action_model.DiT_modules.mmdit import AttentionBackendName, QwenImageTransformerBlock


def tiny_model():
    model = nn.Module()
    model.qwen_vl_interface = nn.Module()
    model.qwen_vl_interface.model = nn.Linear(16, 16)
    model.qwen_vl_interface.model.robot_state_projector = nn.Linear(16, 16)
    model.action_model = nn.Module()
    model.action_model.action_encoder = nn.Linear(16, 16)
    model.action_model.action_decoder = nn.Linear(16, 16)
    model.action_model.model = nn.Module()
    model.action_model.model.transformer_blocks = nn.ModuleList([QwenImageTransformerBlock(16, 2, 8)])
    model.action_model.model.transformer_blocks[0].attn.processor._attention_backend = AttentionBackendName.NATIVE
    return model


class TestActionLoRA(TestCase):
    def setUp(self):
        torch.manual_seed(123)
        config = OmegaConf.load("unifolm_wla/config/training/mmdit_lora_frozen_vlm.yaml")
        self.config = OmegaConf.to_container(config.trainer.lora)
        self.base = tiny_model()

    def test_training_and_export(self):
        model = deepcopy(self.base)
        adapter = ActionLoRA(model, self.config)
        self.assertEqual(len(adapter.scales), 8)
        self.assertEqual(len(adapter.keys), 16)
        before = deepcopy(model.state_dict())
        block = model.action_model.model.transformer_blocks[0]
        args = (torch.randn(2, 4, 16), torch.randn(2, 3, 16), torch.randn(2, 16))
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
        for _ in range(2):
            opt.zero_grad()
            outputs = checkpoint(block, *args, use_reentrant=False)
            sum(x.square().mean() for x in outputs).backward()
            self.assertEqual({n for n, p in model.named_parameters() if p.grad is not None}, adapter.keys)
            opt.step()
        changed = {n for n, p in model.state_dict().items() if not torch.equal(p, before[n])}
        self.assertEqual(changed, adapter.keys)
        model.eval()
        expected = block(*args)
        self.assertEqual(set(adapter.state_dict()), set(self.base.state_dict()))
        accelerator = Mock(is_main_process=True)
        accelerator.save_state.side_effect = lambda path, **kw: Path(path).mkdir(parents=True)
        accelerator.get_state_dict.side_effect = lambda m: m.state_dict()
        with TemporaryDirectory() as tmp:
            save_checkpoint(accelerator, model, Path(tmp), 2, 0, 2, adapter, self.config)
            folder = Path(tmp) / "checkpoints/2"
            self.assertTrue((folder / "COMPLETE").exists())
            self.assertEqual(check_resume(folder, self.config)["step"], 2)
            with self.assertRaises(ValueError):
                check_resume(folder, None)
            self.assertEqual(set(load_file(folder / "adapter.safetensors")), adapter.keys)
            restored = deepcopy(self.base)
            ActionLoRA(restored, self.config).load_adapter(folder / "adapter.safetensors")
            dense = load_file(folder / "model.safetensors")
            self.assertTrue(all(torch.equal(dense[k], v) for k, v in adapter.state_dict().items()))
            self.base.load_state_dict(dense, strict=True)
            for m in (restored, self.base, model):
                actual = m.eval().action_model.model.transformer_blocks[0](*args)
                torch.testing.assert_close(actual, expected)

    def test_options(self):
        for bad in ({"bias": "all"}, {"target_modules": ["to_q", "typo"]}, {"enabled": False}):
            config = deepcopy(self.config)
            config["action_model"].update(bad)
            with self.assertRaises(ValueError):
                ActionLoRA(self.base, config)


if __name__ == "__main__":
    main()
