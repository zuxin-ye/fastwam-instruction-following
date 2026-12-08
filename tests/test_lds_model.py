"""Small real-model checks for the opt-in LDS gradient and checkpoint paths."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is required for model gradient tests")
class LDSModelTests(unittest.TestCase):
    def make_model(self, checkpointing):
        from fastwam.models.wan22.fastwam import FastWAM
        from fastwam.models.wan22.wan_video_dit import WanVideoDiT
        from fastwam.models.wan22.action_dit import ActionDiT
        from fastwam.models.wan22.mot import MoT
        common = dict(hidden_dim=24, ffn_dim=48, text_dim=32, freq_dim=16,
                      eps=1e-6, num_heads=2, attn_head_dim=12, num_layers=3)
        video = WanVideoDiT(**common, in_dim=48, out_dim=48, patch_size=(1, 2, 2),
                            has_image_input=False, seperated_timestep=True,
                            video_attention_mask_mode="first_frame_causal")
        action = ActionDiT(**common, action_dim=7)
        model = FastWAM(video, action, MoT({"video": video, "action": action}),
                        torch.nn.Identity(), text_dim=32)
        return model.enable_lds(rank=2, layers=(0, 1, 2), checkpointing=checkpointing).train()

    def trajectory(self):
        return dict(input_latents=torch.randn(1, 48, 3, 4, 8),
                    context=torch.randn(1, 4, 32), context_mask=torch.ones(1, 4, dtype=torch.bool),
                    action=torch.randn(1, 32, 7))

    def query(self):
        target = torch.zeros(1, 2, 4); target[0, 0, 0] = 1
        valid = torch.zeros(1, 2, 4, dtype=torch.bool); valid[:, :, :2] = True
        return dict(input_latents=torch.randn(1, 48, 1, 4, 8),
                    context=torch.randn(1, 4, 32), context_mask=torch.ones(1, 4, dtype=torch.bool),
                    grounding_target=target, grounding_valid=valid,
                    grounding_weight=valid.float())

    def test_preencoded_vae38_geometry(self):
        from fastwam.models.wan22.fastwam import FastWAM
        # Checks real cached feature geometry without constructing a model or VAE.
        latents = torch.empty(1, 48, 3, 14, 28)
        self.assertEqual(FastWAM._preencoded_video_shape(latents), (1, 9, 224, 448))
        self.assertEqual((latents.shape[-2] // 2, latents.shape[-1] // 2), (7, 14))
        self.assertEqual(FastWAM._preencoded_video_shape(latents, 9), (1, 9, 224, 448))

    def test_checkpoint_preserves_action_gradient_to_video_lora(self):
        eager = self.make_model(False)
        checkpointed = copy.deepcopy(eager)
        checkpointed.mot.mot_checkpoint_mixed_attn = True
        sample = self.trajectory()
        gradients = []
        for model in (eager, checkpointed):
            torch.manual_seed(127)
            loss, _ = model.training_loss(sample)
            params = [p for n, p in model.named_parameters() if "lora_B" in n]
            action_grad = torch.autograd.grad(model.last_loss_tensors["action"], params,
                                              retain_graph=True, allow_unused=True)
            self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in action_grad))
            loss.backward()
            gradients.append([None if p.grad is None else p.grad.detach().clone() for p in params])
            self.assertTrue(all(not p.requires_grad for p in model.action_expert.parameters()))
            model.clear_loss_tensors()
        for left, right in zip(*gradients):
            self.assertEqual(left is None, right is None)
            if left is not None:
                torch.testing.assert_close(left, right, rtol=1e-4, atol=1e-6)

    def test_independent_query_weighting_and_save_reload(self):
        model = self.make_model(True)
        sample = self.query()
        loss, _ = model.localization_only(sample)
        torch.testing.assert_close(loss, model.last_loss_tensors["localization"] * 0.25)
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in model.grounding_heads.parameters()))
        self.assertTrue(all(p.grad is None for p in model.action_expert.parameters()))
        model.clear_loss_tensors()
        with torch.no_grad():
            before, _ = model.localization_only(sample)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pt"
            model.save_checkpoint(path)
            restored = self.make_model(False)
            restored.load_checkpoint(path)
            with torch.no_grad():
                after, _ = restored.localization_only(sample)
            torch.testing.assert_close(before, after)

    def test_reject_wrist_camera_labels(self):
        model = self.make_model(False)
        sample = self.query()
        sample["grounding_valid"][:, :, 3] = True
        with self.assertRaisesRegex(ValueError, "wrist-camera"):
            model.localization_only(sample)


if __name__ == "__main__":
    unittest.main()
