"""Tests for DARE_Merge_LoraStack that run without ComfyUI.

Run from the repository root with: python -m unittest discover -s tests
"""
import importlib.util
import pathlib
import sys
import types
import unittest
from unittest import mock

import torch

LORAS = {}


def load_dare_nodes():
    """Import dare_nodes.py with stand-ins for the ComfyUI modules it needs."""
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_full_path = lambda folder, name: name

    comfy = types.ModuleType("comfy")
    stubs = {"folder_paths": folder_paths, "comfy": comfy}
    for name in ("controlnet", "sd", "utils", "model_management"):
        module = types.ModuleType("comfy." + name)
        setattr(comfy, name, module)
        stubs["comfy." + name] = module
    comfy.utils.load_torch_file = lambda path, safe_load=True: {
        key: value.clone() for key, value in LORAS[path].items()
    }

    path = pathlib.Path(__file__).resolve().parent.parent / "dare_nodes.py"
    spec = importlib.util.spec_from_file_location("dare_nodes", path)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


dare_nodes = load_dare_nodes()


def make_lora(*layers, seed):
    generator = torch.Generator().manual_seed(seed)
    lora = {}
    for layer in layers:
        lora[layer + ".alpha"] = torch.tensor(4.0)
        lora[layer + ".lora_down.weight"] = torch.randn(4, 8, generator=generator)
        lora[layer + ".lora_up.weight"] = torch.randn(8, 4, generator=generator)
    return lora


UNET = "lora_unet_down_blocks_0_proj_in"
UNET_OTHER = "lora_unet_mid_block_proj_in"
TEXT = "lora_te1_text_model_encoder_layers_0_mlp_fc1"


class MergeLoraStackTest(unittest.TestCase):
    def merge(self, stack, loras, seed=7):
        # scale=-1 turns off the regularizer, which needs a GPU
        with mock.patch.dict(LORAS, loras, clear=True):
            return dare_nodes.DARE_Merge_LoraStack().apply_lora_stack(
                stack, lambda_val=1.5, p=0.5, scale=-1, seed=seed)[0]

    def test_layers_in_only_some_loras_are_kept(self):
        loras = {
            "a": make_lora(UNET, TEXT, seed=1),
            "b": make_lora(UNET, UNET_OTHER, seed=2),
        }
        strengths = {"a": 0.5, "b": 2.0}

        for order in (["a", "b"], ["b", "a"]):
            with self.subTest(order=order):
                # Without the random mask the merge is a plain weighted sum
                with mock.patch.object(dare_nodes, "apply_dare", lambda delta, p: delta):
                    merged = self.merge([(name, strengths[name], 1.0) for name in order], loras)

                self.assertEqual(set(merged), set(loras["a"]) | set(loras["b"]))
                for key, value in merged.items():
                    if "alpha" in key:
                        expected = torch.tensor(1.0)
                    else:
                        expected = sum(1.5 * strengths[name] * loras[name][key]
                                       for name in order if key in loras[name])
                    torch.testing.assert_close(value, expected)

    def test_keys_that_are_not_deltas_need_every_lora(self):
        # Adding up or masking a DoRA magnitude, a shape, a replacement weight or a module's
        # settings breaks the layer, so a stack with a LoRA that lacks one merges as if no LoRA
        # had it
        regular = make_lora(UNET, seed=1)
        plain = make_lora(UNET, TEXT, seed=2)
        settings = torch.tensor(list(b'{"attention": "sdpa"}'), dtype=torch.uint8)
        extras = {
            UNET + ".dora_scale": torch.full((8, 1), 3.0),
            TEXT + ".dora_scale": torch.full((8, 1), 3.0),
            # The same magnitude as PEFT and diffusers name it, which ComfyUI doesn't load
            UNET + ".lora_magnitude_vector": torch.full((8,), 3.0),
            UNET + ".rescale": torch.ones(8, 1),
            UNET + ".reshape_weight": torch.tensor([8, 8]),
            UNET + ".set_weight": torch.full((8, 8), 3.0),
            "diffusion_model.blocks.0.comfy_attention.config": settings,
            "diffusion_model.target_embeddings.config": torch.full((3, 8), 3.0),
            # Control LoRAs as they are in the files, before ComfyUI renames these to set_weight
            "double_blocks.0.img_attn.norm.query_norm.scale": torch.ones(8),
            "single_blocks.0.norm.key_norm.scale": torch.ones(8),
            "video_embedder.weight": torch.full((8, 8), 3.0),
            "video_embedder.bias": torch.full((8,), 3.0),
            # Whole weights that a trainer saved next to the LoRA
            "unet.x_embedder.weight": torch.full((8, 8), 3.0),
        }

        for name, extra in extras.items():
            special = {**plain, name: extra}
            for order in (["regular", "special"], ["special", "regular"],
                          ["special", "regular", "special"]):
                with self.subTest(key=name, order=order):
                    stack = [(lora, 1.0, 1.0) for lora in order]
                    with mock.patch.object(dare_nodes, "apply_dare", lambda delta, p: delta):
                        merged = self.merge(stack, {"regular": regular, "special": special})
                        expected = self.merge(stack, {"regular": regular, "special": plain})

                    self.assertEqual(set(merged), set(expected))
                    for key, value in expected.items():
                        self.assertTrue(torch.equal(merged[key], value), key)

    def test_integer_keys_that_are_not_deltas_are_left_out(self):
        # A masked and scaled shape or JSON text makes ComfyUI fail when it applies the LoRA
        plain = make_lora(UNET, seed=1)
        special = {
            **plain,
            UNET + ".reshape_weight": torch.tensor([8, 8]),
            "diffusion_model.blocks.0.comfy_attention.config": torch.tensor(
                list(b"{}"), dtype=torch.uint8),
        }

        for order in (["special"], ["special", "special"]):
            with self.subTest(order=order):
                merged = self.merge([(name, 1.0, 1.0) for name in order], {"special": special})
                self.assertEqual(set(merged), set(plain))

    def test_middle_tensor_needs_every_lora_with_the_layer(self):
        # Without it the other tensors have different shapes, so ComfyUI can't combine a middle
        # tensor from one LoRA with a layer that another LoRA has in the plain form
        formats = {
            "lora": (["lora_up.weight", "lora_down.weight"], ["lora_mid.weight"]),
            "loha": (["hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b"], ["hada_t1", "hada_t2"]),
            "lokr": (["lokr_w1", "lokr_w2_a", "lokr_w2_b"], ["lokr_t2"]),
        }

        for name, (common, middle) in formats.items():
            def layer(layer_name, parts):
                return {layer_name + "." + part: torch.ones(4, 4) for part in parts}

            loras = {
                "plain": layer(UNET, common),
                "tucker": {**layer(UNET, common + middle), **layer(UNET_OTHER, common + middle)},
                "other": layer(TEXT, common),
            }
            for order, kept in ((["plain", "tucker"], [UNET_OTHER]),
                                (["tucker", "plain"], [UNET_OTHER]),
                                (["plain", "other", "tucker"], [UNET_OTHER]),
                                (["other", "tucker", "plain"], [UNET_OTHER]),
                                (["other", "tucker"], [UNET, UNET_OTHER]),
                                (["tucker", "tucker"], [UNET, UNET_OTHER])):
                with self.subTest(format=name, order=order):
                    merged = self.merge([(lora, 1.0, 1.0) for lora in order], loras)

                    expected = {layer_name + "." + part for layer_name in kept for part in middle}
                    for lora in order:
                        expected |= {key for key in loras[lora] if not key.endswith(tuple(middle))}
                    self.assertEqual(set(merged), expected)

    def test_alpha_needs_every_lora_with_the_layer(self):
        # ComfyUI applies a layer without alpha at full strength, and the node sets alpha to 1
        def without_alpha(lora):
            return {key: value for key, value in lora.items() if not key.endswith(".alpha")}

        loras = {
            "with": make_lora(UNET, UNET_OTHER, seed=1),
            "without": without_alpha(make_lora(UNET, TEXT, seed=2)),
        }
        for order in (["with", "without"], ["without", "with"], ["with", "without", "with"],
                      ["without", "with", "with"]):
            with self.subTest(order=order):
                merged = self.merge([(name, 1.0, 1.0) for name in order], loras)

                self.assertEqual({key for key in merged if key.endswith(".alpha")},
                                 {UNET_OTHER + ".alpha"})
                self.assertEqual(without_alpha(merged).keys(),
                                 without_alpha(loras["with"]).keys() | loras["without"].keys())

    def test_dora_scale_in_every_lora_is_merged(self):
        key = UNET + ".dora_scale"
        loras = {
            "a": {**make_lora(UNET, seed=1), key: torch.full((8, 1), 2.0)},
            "b": {**make_lora(UNET, TEXT, seed=2), key: torch.full((8, 1), 3.0)},
        }

        for order in ("ab", "ba"):
            with self.subTest(order=order):
                with mock.patch.object(dare_nodes, "apply_dare", lambda delta, p: delta):
                    merged = self.merge([(name, 1.0, 1.0) for name in order], loras)

                torch.testing.assert_close(merged[key], torch.full((8, 1), 1.5 * (2.0 + 3.0)))

    def test_matching_layers_merge_as_before(self):
        loras = {"a": make_lora(UNET, TEXT, seed=1), "b": make_lora(UNET, TEXT, seed=2)}

        merged = self.merge([("a", 0.5, 1.0), ("b", 2.0, 1.0)], loras, seed=7)

        torch.manual_seed(7)
        parts = [dare_nodes.merge_weights(loras[name], 0.5, 1.5, 1, strength, 2)
                 for name, strength in (("a", 0.5), ("b", 2.0))]
        # The regularizer draws random numbers per key, so key order matters too
        self.assertEqual(list(merged), list(loras["a"]))
        for key, value in merged.items():
            expected = torch.ones(()) if "alpha" in key else parts[0][key] + parts[1][key]
            self.assertTrue(torch.equal(value, expected), key)


if __name__ == "__main__":
    unittest.main()
