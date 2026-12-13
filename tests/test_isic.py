import hashlib
import json
from types import SimpleNamespace

import pytest

from contourmpq import isic
from contourmpq.__main__ import main


IMAGES = ["ISIC_0000001.jpg", "ISIC_0000002.jpg"]
MASKS = ["ISIC_0000001_segmentation.png", "ISIC_0000002_segmentation.png"]


def test_original_isic_names_and_pair_order():
    isic.check_pairs(IMAGES, MASKS)
    for images, masks in [
        (IMAGES, MASKS[:1]),
        (IMAGES, MASKS[::-1]),
        (IMAGES * 2, MASKS * 2),
        (["1.jpg"], MASKS[:1]),
        (IMAGES, ["ISIC_0000001.png", MASKS[1]]),
    ]:
        with pytest.raises(ValueError):
            isic.check_pairs(images, masks)


def test_manifest_hash_covers_order_and_filenames():
    original = isic._manifest(IMAGES, [1, 0], 43, "calibration32")
    digest = original.pop("manifest_sha256")
    assert original["entries"][0]["image_path"] == "images/ISIC_0000002.jpg"
    assert original["entries"][0]["source_index"] == 1
    assert original["entries"][0]["order_index"] == 0
    encoded = json.dumps(original, separators=(",", ":"), sort_keys=True).encode()
    assert hashlib.sha256(encoded).hexdigest() == digest
    assert isic._manifest(IMAGES, [0, 1], 43, "calibration32")["manifest_sha256"] != digest
    with pytest.raises(ValueError, match="seed"):
        isic.verified_draw(IMAGES, 46)


def test_prepare_isic_verifies_all_draws_before_writing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(isic, "open_dataset", lambda root: SimpleNamespace(img_files=IMAGES))
    monkeypatch.setattr(isic, "_draw", lambda seed: ([0], [1]))
    valid = {
        seed: (
            isic._manifest(IMAGES, [0], seed, "calibration32")["manifest_sha256"],
            isic._manifest(IMAGES, [1], seed, "evaluation_all_noncal2562")["manifest_sha256"],
        )
        for seed in isic.SEEDS
    }
    output = tmp_path / "splits"
    args = ["prepare-isic", "--data-root", str(tmp_path), "--output", str(output)]
    monkeypatch.setattr(isic, "EXPECTED", {**valid, 45: valid[43]})
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    assert "seed 45" in capsys.readouterr().err
    assert not output.exists()

    monkeypatch.setattr(isic, "EXPECTED", valid)
    assert main(args) == 0
    hashes = json.loads(capsys.readouterr().out)
    assert len(hashes) == len(list(output.iterdir())) == 6
    for filename, digest in hashes.items():
        payload = json.loads((output / filename).read_text())
        assert digest == payload["manifest_sha256"]
        assert payload["case_count"] == 1
    with pytest.raises(FileExistsError):
        isic.prepare(tmp_path, output)


def test_real_draw_sizes_and_cpu_rng_isolation():
    torch = pytest.importorskip("torch")
    state = torch.random.get_rng_state()
    order = torch.randperm(2594, generator=torch.Generator().manual_seed(42)).tolist()
    draws = set()
    for seed in isic.SEEDS:
        cal, ev = isic._draw(seed)
        excluded = set(cal)
        assert len(cal) == len(excluded) == 32
        assert len(ev) == 2562
        assert excluded.issubset(order[:2075])
        assert ev == [i for i in order if i not in excluded]
        assert (cal, ev) == isic._draw(seed)
        draws.add(tuple(cal))
    assert len(draws) == 3
    assert torch.equal(state, torch.random.get_rng_state())


def test_isic_and_polyp_tensor_parity(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    pytest.importorskip("skimage")
    from PIL import Image
    from pilot_phase1.dataset import PolypDataset

    for directory in ("images", "masks"):
        (tmp_path / directory).mkdir()
    rgb = np.arange(16 * 16 * 3).astype("uint8").reshape(16, 16, 3)
    mask = np.full((16, 16), 127, dtype="uint8")
    mask[4:12, 2:10] = 128
    Image.fromarray(rgb).save(tmp_path / "images" / IMAGES[0])
    Image.fromarray(mask).save(tmp_path / "masks" / MASKS[0])
    with pytest.raises(ValueError, match="2594"):
        isic.open_dataset(tmp_path)
    monkeypatch.setattr(isic, "CASES", 1)
    actual = isic.open_dataset(tmp_path)[0]
    (tmp_path / "masks" / MASKS[0]).rename(tmp_path / "masks" / "ISIC_0000001.png")
    expected = PolypDataset(tmp_path, image_size=1024, bbox_shift=0)[0]
    for key in ("image", "mask_256", "mask_1024", "bbox", "omega_freq"):
        assert torch.equal(actual[key], expected[key])
    assert tuple(actual["image"].shape) == (3, 1024, 1024)
    assert actual["bbox"].tolist() == [128, 256, 639, 767]
