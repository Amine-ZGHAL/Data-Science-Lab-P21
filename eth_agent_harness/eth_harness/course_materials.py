"""Document types shared by the course extractor and chunker."""

MATERIAL_TYPES = ("summary", "cheatsheet", "formulas")


def material_type_for(stem, explicit=None):
    if explicit is not None:
        return explicit
    name = "".join(char for char in stem.casefold() if char.isalnum())
    if "cheatsheet" in name:
        return "cheatsheet"
    if "formula" in name:
        return "formulas"
    return "summary"
