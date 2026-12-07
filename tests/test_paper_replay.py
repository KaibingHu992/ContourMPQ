from collections import Counter

from contourmpq.paper import replay_paper
from contourmpq.protocol import ROOT, SEEDS


def test_paper_reference_replay_keeps_all_calibration_draws(tmp_path):
    output = tmp_path / "paper"
    replay_paper(ROOT / "reference", output, tex_only=True)

    for file, group_count in (("paired_holdout_draws.dat", 4), ("dataset_holdout_draws.dat", 3)):
        _, *rows = (output / "figure_data" / file).read_text().splitlines()
        draws = Counter((int(row.split()[0]), int(row.split()[1])) for row in rows)
        assert draws == Counter((group, seed) for group in range(group_count) for seed in SEEDS)
    assert "0.8358" in (output / "tables" / "table_2_polyp.tex").read_text()
    assert "-0.17,1.11" in (output / "tables" / "appendix_holdout_table.tex").read_text()
