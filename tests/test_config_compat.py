import json
import tempfile
import unittest
from pathlib import Path

from src.config_compat import add_legacy_rope_keys, write_legacy_rope_keys

# Shape of config.json as transformers 5.x saves a Qwen3 checkpoint.
V5_CONFIG = {
    "model_type": "qwen3",
    "dtype": "bfloat16",
    "max_position_embeddings": 262144,
    "rope_parameters": {"rope_theta": 5000000, "rope_type": "default"},
}


class AddLegacyRopeKeysTest(unittest.TestCase):
    def test_adds_top_level_rope_theta_from_rope_parameters(self):
        config = add_legacy_rope_keys(V5_CONFIG)
        self.assertEqual(config["rope_theta"], 5000000)
        self.assertIsNone(config["rope_scaling"])
        self.assertEqual(config["torch_dtype"], "bfloat16")
        # transformers 5.x keys and other fields are kept unchanged.
        self.assertEqual(config["rope_parameters"], V5_CONFIG["rope_parameters"])
        self.assertEqual(config["max_position_embeddings"], 262144)

    def test_non_default_rope_type_becomes_rope_scaling(self):
        config = dict(V5_CONFIG, rope_parameters={"rope_theta": 1e6, "rope_type": "yarn", "factor": 4.0})
        config = add_legacy_rope_keys(config)
        self.assertEqual(config["rope_theta"], 1e6)
        self.assertEqual(config["rope_scaling"], {"rope_type": "yarn", "factor": 4.0})

    def test_legacy_config_is_unchanged(self):
        legacy = {"model_type": "qwen3", "rope_theta": 5000000, "rope_scaling": None, "torch_dtype": "bfloat16"}
        self.assertEqual(add_legacy_rope_keys(legacy), legacy)

    def test_does_not_mutate_input(self):
        original = json.loads(json.dumps(V5_CONFIG))
        add_legacy_rope_keys(V5_CONFIG)
        self.assertEqual(V5_CONFIG, original)

    def test_write_patches_config_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(V5_CONFIG), encoding="utf-8")
            write_legacy_rope_keys(directory)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["rope_theta"], 5000000)


if __name__ == "__main__":
    unittest.main()
