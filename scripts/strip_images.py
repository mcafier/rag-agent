"""Remove images from a PDF and check that the extracted text is unchanged.

Only for papers whose licence allows adaptations (CC BY). The pipeline reads
text only, so figures add size and nothing else; page numbers are preserved.

Usage: uv run python scripts/strip_images.py original.pdf stripped.pdf
"""
import sys

from pypdf import PdfReader, PdfWriter


def page_texts(path: str) -> list[str]:
    return [page.extract_text() for page in PdfReader(path).pages]


def strip_images(src: str, dst: str) -> None:
    writer = PdfWriter(clone_from=src)
    writer.remove_images()
    # Drop the image data that no page references any more
    writer.compress_identical_objects(remove_duplicates=True, remove_unreferenced=True)
    with open(dst, "wb") as f:
        writer.write(f)


if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    strip_images(src, dst)

    before, after = page_texts(src), page_texts(dst)

    def squash(text: str) -> str:
        return "".join(text.split())  # compare characters, ignoring whitespace

    exact = [i + 1 for i, (a, b) in enumerate(zip(before, after)) if a != b]
    content = [i + 1 for i, (a, b) in enumerate(zip(before, after)) if squash(a) != squash(b)]
    print(f"{dst}: {len(before)} -> {len(after)} pages; "
          f"pages differing exactly: {exact}; differing beyond whitespace: {content}")
    # Whitespace-only differences come from line breaks inside figure labels
    if len(before) != len(after) or content:
        sys.exit(1)
