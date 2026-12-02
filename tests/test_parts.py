from pathlib import Path

from PIL import Image

from fovea.data import Example
from fovea.parts import audit, scene_point
from fovea.metrics import paired_comparisons
import pytest


def test_upstream_crop_geometry():
    assert scene_point(220, 200, (441,400), 720, 96, 512) == (264,264)
    assert scene_point(20, 200, (441,400), 720, 96, 512) is None
    assert scene_point(608, 608, (720,720), 720, 96, 512) is None


def test_audit_new_detail_and_denominators(tmp_path: Path):
    parts = tmp_path / "parts"
    parts.mkdir()
    (parts / "parts.txt").write_text("1 bill\n2 left wing\n3 crown\n4 tail\n")
    (parts / "part_locs.txt").write_text(
        "1 1 112 112 1\n1 2 352 352 1\n1 3 8 8 1\n1 4 118 118 0\n")
    image = tmp_path / "bird.jpg"
    Image.new("RGB", (720,720)).save(image)
    examples = [Example(1, 0, "test", image)]
    base = dict(id=1, label=0, first_prediction=1)
    rows = [dict(base, policy="learned", prediction=0, fixations=[[256,256],[16,16]]),
            dict(base, policy="center", prediction=1, fixations=[[256,256]])]
    summary, details = audit(rows, examples, tmp_path, 127, 720, 96)
    assert details[0]["visible_before_crop"] == 3
    assert details[0]["visible_in_scene"] == 2
    assert details[0]["acquired_native_parts"] == ["bill"]
    assert summary["learned"]["corrected"]["second_looks_with_new_native_detail"] == 1
    assert summary["center"]["stayed_wrong"]["second_looks"] == 0


def test_policy_comparison_pairs_by_id_and_checks_cost():
    rows = [dict(id=i, policy=mode, label=0, prediction=int(mode != "learned" and i == 1),
                 tokens=254) for mode in ("learned","random","fixed","coverage") for i in (2,1)]
    result = paired_comparisons(rows[::-1], 42)["random"]
    assert (result["wins"], result["losses"], result["accuracy_difference"]) == (1,0,0.5)
    rows[-1]["tokens"] -= 1
    with pytest.raises(ValueError, match="unmatched"):
        paired_comparisons(rows, 42)
