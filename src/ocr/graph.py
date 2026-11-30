"""Wiring only: one page in, its words and lines out.

read_page -> fix_orientation -> unwarp_page -> detect_text -> recognise_text -> assemble_page
"""

from operonx import END, START, graph

from .ops import assemble_page, detect_text, fix_orientation, read_page, recognise_text, unwarp_page


@graph
def ocr_page(id, path, page=0, dpi=200, doc_ori=True, unwarp=False, textline_ori=False):
    source = read_page(path=path, page=page, dpi=dpi)
    upright = fix_orientation(img=source["img"], enabled=doc_ori)
    flat = unwarp_page(img=upright["img"], enabled=unwarp)
    found = detect_text(img=flat["img"])
    read = recognise_text(img=flat["img"], boxes=found["boxes"], textline_ori=textline_ori)
    result = assemble_page(
        id=id,
        path=path,
        page=page,
        source=source["img"],
        img=flat["img"],
        rotation=upright["rotation"],
        maps=flat["maps"],
        boxes=found["boxes"],
        skew=found["skew"],
        texts=read["texts"],
        scores=read["scores"],
    )
    START >> source >> upright >> flat >> found >> read >> result >> END
