import re


def verify_citations(report: str, papers: list) -> dict:

    citations = re.findall(r"\[(\d+)\]", report)

    citation_ids = {int(c) for c in citations}

    valid_ids = set(range(1, len(papers) + 1))

    valid = citation_ids.intersection(valid_ids)
    invalid = citation_ids.difference(valid_ids)
    unused = valid_ids.difference(citation_ids)

    return {
        "valid_citations": sorted(valid),
        "invalid_citations": sorted(invalid),
        "unused_sources": sorted(unused),
        "total_citations": len(citations)
    }