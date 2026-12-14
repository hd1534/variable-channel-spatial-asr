"""Check that editing a heading cannot break figure regeneration."""

import re
import unittest
from pathlib import Path

from tools_make_figures import inject


class FigureInjectionTest(unittest.TestCase):
    """Exercise the published page in memory, including missing markers."""

    def test_mirror_survives_heading_edits(self) -> None:
        """Rebuild twice, then restore a missing figure at the same location."""
        page: str = (Path(__file__).resolve().parents[1] / "docs/index.html").read_text(encoding="utf-8")
        start: int = page.index("<h4>", page.index('id="lim-constraints"'))
        renamed: str = page[:start] + "<h4>수정한 제목" + page[page.index("</h4>", start):]
        rebuilt: str = inject(renamed)
        self.assertEqual(rebuilt.count("<!-- fig:mirror -->"), 1)
        self.assertTrue(inject(rebuilt) == rebuilt, "Second pass changed the page")
        missing: str = re.sub(r"\n<!-- fig:mirror -->.*?<!-- /fig:mirror -->", "", rebuilt, flags=re.S)
        self.assertTrue(inject(missing) == rebuilt, "Mirror figure was not restored in place")
