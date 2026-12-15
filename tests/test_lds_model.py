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
    def make_model(self, checkpointing, coefficient=0.25, subcells=1):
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
        return model.enable_lds(rank=2, layers=(0, 1, 2), checkpointing=checkpointing,
                                lambda_localization=coefficient, head_subcells=subcells).train()

    def trajectory(self):
        return dict(input_latents=torch.randn(1, 48, 3, 4, 8),
                    context=torch.randn(1, 4, 32), context_mask=torch.ones(1, 4, dtype=torch.bool),
                    action=torch.randn(1, 32, 7))

    def query(self, subcells=1):
        target = torch.zeros(1, 2*subcells, 4*subcells); target[0, 0, 0] = 1
        valid = torch.zeros_like(target, dtype=torch.bool); valid[:, :, :2*subcells] = True
        return dict(input_latents=torch.randn(1, 48, 1, 4, 8),
                    context=torch.randn(1, 4, 32), context_mask=torch.ones(1, 4, dtype=torch.bool),
                    grounding_target=target, grounding_valid=valid,
                    grounding_weight=valid.float())

    def test_fine_head_cell_axis_order(self):
        from fastwam.models.wan22.lds import spatial_head_logits
        # Each token carries its ID; biases identify row-major (dy,dx).
        head = torch.nn.Linear(1, 16)
        with torch.no_grad():
            head.weight.fill_(100)
            head.bias.copy_(torch.arange(16))
        feature = torch.arange(6, dtype=torch.float32).reshape(1, 6, 1)
        logits = spatial_head_logits(feature, head, (2, 3))
        self.assertEqual(tuple(logits.shape), (1, 8, 12))
        for ty in range(2):
            for tx in range(3):
                for dy in range(4):
                    for dx in range(4):
                        self.assertEqual(logits[0, ty*4+dy, tx*4+dx].item(), (ty*3+tx)*100+dy*4+dx)

    def test_b_has_no_heads_and_matches_c_initial_lora_and_rng(self):
        torch.manual_seed(42)
        b = self.make_model(False, coefficient=0, subcells=4)
        rng_b = torch.get_rng_state().clone()
        torch.manual_seed(42)
        c = self.make_model(False, subcells=4)
        self.assertEqual(len(b.grounding_heads), 0)
        self.assertTrue(torch.equal(rng_b, torch.get_rng_state()))
        bp = {n: p for n,p in b.named_parameters() if "lora" in n}
        cp = {n: p for n,p in c.named_parameters() if "lora" in n}
        self.assertEqual(set(bp), set(cp))
        for name in bp:
            torch.testing.assert_close(bp[name], cp[name], rtol=0, atol=0)
        loss, _ = b.training_loss(self.trajectory())
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in bp.values()))
        with self.assertRaisesRegex(RuntimeError, "positive coefficient"):
            b.localization_only(self.query(4))

    def test_fine_query_gradient_and_coarse_labels_rejected(self):
        model = self.make_model(True, subcells=4)
        loss, _ = model.localization_only(self.query(4))
        loss.backward()
        self.assertTrue(all(head.out_features == 16 for head in model.grounding_heads.values()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for n,p in model.named_parameters() if "lora_B" in n))
        with self.assertRaisesRegex(ValueError, "geometry differs"):
            model.localization_only(self.query())

    def test_legacy_full_checkpoint_and_geometry_mismatch(self):
        old = self.make_model(False)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.pt"
            old.save_checkpoint(path)
            payload = torch.load(path, weights_only=False)
            payload["lds_config"].pop("head_subcells")
            torch.save(payload, path)
            restored = self.make_model(False)
            restored.load_checkpoint(path)
            fine = self.make_model(False, subcells=4)
            with self.assertRaisesRegex(ValueError, "geometry differs"):
                fine.load_checkpoint(path)

    def test_adapter_loader_validates_base_and_restores_b_and_c(self):
        for coefficient in (0, 0.25):
            with self.subTest(coefficient=coefficient):
                source = self.make_model(False, coefficient=coefficient, subcells=4)
                state = {n: p.detach().clone() + 0.125 for n,p in source.named_parameters() if p.requires_grad}
                payload = {"training_config": dict(rank=2, layers=[0,1,2],
                           lambda_localization=coefficient, head_subcells=4),
                           "identity": {"base_checkpoint_sha256":"base"}, "trainable_state":state}
                restored = self.make_model(False, coefficient=coefficient, subcells=4)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "adapter.pt"; torch.save(payload,path)
                    with self.assertRaisesRegex(ValueError,"base checkpoint identity"):
                        restored.load_adapter_checkpoint(path, expected_base_sha256="wrong")
                    restored.load_adapter_checkpoint(path, expected_base_sha256="base")
                for name, value in state.items():
                    torch.testing.assert_close(dict(restored.named_parameters())[name], value)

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
