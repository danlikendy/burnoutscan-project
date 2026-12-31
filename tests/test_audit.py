import re
from pathlib import Path
import pytest
from audit import metrics, recover, results


def test_reports():
    assert list(results().values()) == [
        (15, 5, 7, 1),
        (13, 7, 6, 2),
        (9, 11, 7, 1),
        (20, 0, 8, 0),
    ]


def test_inconsistent_report():
    with pytest.raises(ValueError, match="found 0"):
        recover("negative 1.00 1.00 1.00 2\npositive 1.00 1.00 1.00 1\naccuracy 0.00 3")


def test_published_numbers():
    page = Path("docs/index.html").read_text()
    for name, counts in results().items():
        stats = metrics(*counts)
        precision, recall, _ = stats["positive"]
        row = page.split(f"<tr><th>{name}</th>")[1].split("</tr>")[0]
        assert re.findall("<td>(.*?)</td>", row) == [
            f"{precision:.1%}" if counts[1] + counts[3] else "—",
            f"{recall:.1%}",
            f"{stats['accuracy'][0]:.1%}",
        ]
    assert page.count('class="hit"') == 3
    assert page.count('class="miss"') == 12
    assert "<script" not in page
