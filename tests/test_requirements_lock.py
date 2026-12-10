"""requirements.lock must cover requirements.txt, and the image must install
from it with hashes (issue #42). No network."""

import importlib.util
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / "requirements.lock"

_spec = importlib.util.spec_from_file_location("make_lock", ROOT / "scripts" / "make_lock.py")
make_lock = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_lock)


def _version_key(v):
    return tuple(int(x) for x in re.findall(r"\d+", v))


def _direct_requirements():
    """[(name, operator, version)] from requirements.txt."""
    out = []
    for raw in (ROOT / "requirements.txt").read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"([A-Za-z0-9._-]+)\s*(==|>=)\s*([A-Za-z0-9._+!-]+)", line)
        assert m, f"requirements.txt line this test cannot read: {raw!r}"
        out.append((make_lock.normalize(m.group(1)), m.group(2), m.group(3)))
    return out


class WheelFilterTests(unittest.TestCase):
    def test_keeps_what_the_image_can_install(self):
        for name in (
            "numpy-2.4.6-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "numpy-2.4.6-cp311-cp311-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "rich-15.0.0-py3-none-any.whl",
            "six-1.17.0-py2.py3-none-any.whl",
            "cryptography-46.0.0-cp38-abi3-manylinux_2_28_x86_64.whl",   # stable ABI, older tag
            "cryptography-46.0.0-cp311-abi3-manylinux_2_28_aarch64.whl",
        ):
            self.assertTrue(make_lock.wheel_usable(name), name)

    def test_drops_what_it_cannot(self):
        for name in (
            "numpy-2.4.6-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",  # other Python
            "numpy-2.4.6-cp310-cp310-manylinux_2_28_x86_64.whl",       # older, not abi3
            "cryptography-46.0.0-cp312-abi3-manylinux_2_28_x86_64.whl",  # abi3 but needs 3.12+
            "numpy-2.4.6-cp311-cp311-musllinux_1_2_x86_64.whl",        # musl
            "numpy-2.4.6-cp311-cp311-macosx_14_0_arm64.whl",
            "numpy-2.4.6-cp311-cp311-win_amd64.whl",
            "numpy-2.4.6-cp311-cp311-manylinux_2_28_ppc64le.whl",      # other CPU
            "numpy-2.4.6-pp311-pypy311_pp73-manylinux_2_28_x86_64.whl",
            "broken.whl",
        ):
            self.assertFalse(make_lock.wheel_usable(name), name)

    def test_usable_hashes_keeps_sdists(self):
        files = [
            {"filename": "pkg-1.0.tar.gz", "digests": {"sha256": "a" * 64}},
            {"filename": "pkg-1.0-cp311-cp311-win_amd64.whl", "digests": {"sha256": "b" * 64}},
            {"filename": "pkg-1.0-py3-none-any.whl", "digests": {"sha256": "c" * 64}},
        ]
        self.assertEqual(make_lock.usable_hashes(files), ["a" * 64, "c" * 64])


class FreezeTests(unittest.TestCase):
    def test_parse_freeze_normalises_names(self):
        self.assertEqual(make_lock.parse_freeze("ib_insync==0.9.86\nPyYAML==6.0\n\n# x\n"),
                         [("ib-insync", "0.9.86"), ("pyyaml", "6.0")])

    def test_parse_freeze_rejects_unpinned(self):
        for bad in ("-e git+https://example.com/x.git#egg=x", "pkg @ file:///tmp/pkg", "pkg>=1.0"):
            with self.assertRaises(ValueError):
                make_lock.parse_freeze(bad)

    def test_render_round_trips_and_compare_reports_drift(self):
        pins = [("a", "1.0"), ("b", "2.0")]
        text = make_lock.render(pins, {"a": ["1" * 64], "b": ["2" * 64, "3" * 64]}, "test")
        lock = make_lock.parse_lock(text)
        self.assertEqual(lock, {"a": ("1.0", ["1" * 64]), "b": ("2.0", ["2" * 64, "3" * 64])})
        self.assertEqual(make_lock.compare(pins, lock), [])
        self.assertEqual(make_lock.compare([("a", "1.1"), ("c", "3.0")], lock),
                         ["a: installed 1.1, lock 1.0", "b: installed missing, lock 2.0",
                          "c: installed 3.0, lock missing"])


@unittest.skipUnless(LOCK.exists(), "requirements.lock is not in this tree")
class LockFileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lock = make_lock.parse_lock(LOCK.read_text())

    def test_every_entry_is_pinned_and_hashed(self):
        self.assertGreater(len(self.lock), 10)
        for name, (version, hashes) in self.lock.items():
            self.assertTrue(version, name)
            self.assertTrue(hashes, f"{name} has no hash")
            for h in hashes:
                self.assertRegex(h, r"^[0-9a-f]{64}$", name)

    def test_lock_covers_requirements_txt(self):
        for name, op, wanted in _direct_requirements():
            self.assertIn(name, self.lock, f"{name} is in requirements.txt but not in requirements.lock")
            locked = self.lock[name][0]
            if op == "==":
                self.assertEqual(locked, wanted, f"{name}: requirements.txt pins {wanted}, lock has {locked}")
            else:
                self.assertGreaterEqual(_version_key(locked), _version_key(wanted),
                                        f"{name}: lock has {locked}, requirements.txt wants >= {wanted}")

    def test_image_installs_from_the_lock_with_hashes(self):
        dockerfile = (ROOT / "Dockerfile").read_text()
        self.assertRegex(dockerfile, r"(?m)^FROM \S+@sha256:[0-9a-f]{64}\s*$", "base image is not pinned by digest")
        self.assertIn("pip install --no-cache-dir --require-hashes -r requirements.lock", dockerfile)
        self.assertRegex(dockerfile, r"(?m)^ARG REQUIREMENTS=requirements\.lock\s*$",
                         "the default build must use the lock")


if __name__ == "__main__":
    unittest.main()
