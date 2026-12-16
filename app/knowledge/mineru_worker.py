"""Run only in the dedicated MinerU environment, never in the FastAPI process."""

import json
import sys
from pathlib import Path

from bs4 import BeautifulSoup
from mineru.parser import parse
from mineru.render import render_content_list


def visual_text(html: str) -> str:
    """Keep table rows and visible labels, excluding embedded image bytes."""
    if not html or "<" not in html:
        return html
    soup = BeautifulSoup(html, "html.parser")
    for image in soup.find_all("img"):
        image.replace_with(image.get("alt") or image.get("title") or "")
    for table in reversed(soup.find_all("table")):
        rows = []
        for tr in table.find_all("tr"):
            cells = [cell.get_text(" ", strip=True).replace("|", r"\|") for cell in tr.find_all(["th", "td"])]
            if any(cells):
                rows.append(cells)
        if rows:
            width = max(map(len, rows))
            rows.insert(1, ["---"] * width)
            table.replace_with("\n".join(
                "| " + " | ".join(row + [""] * (width - len(row))) + " |" for row in rows
            ))
    return soup.get_text("\n", strip=True)


def main(source: Path, output: Path, tier: str) -> None:
    result = parse(source, tier=tier)
    items = render_content_list(result.middle_json)
    for item in items:
        item.pop("img_path", None)
        for key in ("content", "table_body"):
            if item.get(key):
                item[key] = visual_text(item[key])
    output.write_text(
        json.dumps({"items": items, "pages": len(result.middle_json.pages)}, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
