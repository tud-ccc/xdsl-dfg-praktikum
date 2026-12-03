def matching_brackets(source: str) -> dict[int, int]:
    openings: list[int] = []
    matches: dict[int, int] = {}
    for index, char in enumerate(source):
        if char == "[":
            openings.append(index)
        elif char == "]":
            if not openings:
                raise SyntaxError(f"unmatched ']' at offset {index}")
            opening = openings.pop()
            matches[opening] = index
            matches[index] = opening
    if openings:
        raise SyntaxError(f"unmatched '[' at offset {openings[-1]}")
    return matches
