"""64-Maze Blitz solver.

Each maze is packed into one Python integer: the maze text is translated
so open cells become the character '1' and walls and row breaks become
'0', then read as a binary number.  A row break therefore leaves a zero
guard bit between rows, so shifting the frontier left or right by one
can never wrap into the neighbouring row, and shifting by the row width
moves one row up or down.  Breadth-first search then expands the whole
frontier at once with a handful of big-integer operations per layer,
masking against the still-unvisited open cells.

That is ideal while the frontier is wide, but a one-cell-wide corridor
may need thousands of layers.  When the frontier stays tiny while many
cells remain unvisited, the search switches to an ordinary cell-by-cell
queue over a byte grid expanded from the unvisited mask; if the queue
frontier grows wide again it packs back into integer form and resumes
the bit-parallel search.  Either way the answer is the exact BFS layer
at which the exit is first reached, or -1 when the frontier dies out.

Input is the single file in /input, answers go to the matching file in
/output; with no /input the program reads standard input and writes
standard output instead, which is how the public sample is checked.
"""

import os

# Open cells and the exit/start become '1'; walls and row breaks '0'.
_TO_BITS = bytes.maketrans(b".#SE\n", b"10110")
# Byte-grid values 0/1 back to the characters '0'/'1' for repacking.
_TO_CHARS = bytes.maketrans(b"\x00\x01", b"01")
# Expand one byte of a mask into its eight bits, least significant first.
_EXPAND = [bytes((value >> shift) & 1 for shift in range(8))
           for value in range(256)]


def solve_maze(chunk, cols):
    """Shortest S-to-E step count for one maze, or -1 if unreachable.

    chunk is the maze text with rows joined by single newlines and no
    trailing newline; cols is the number of columns.
    """
    width = cols + 1            # row stride including the guard bit
    size = len(chunk)
    start_at = chunk.find(b"S")
    exit_at = chunk.find(b"E")
    # Neighbouring start and exit need no search at all: both cells are
    # open by definition, so the answer is the single step between them.
    start_row, start_col = divmod(start_at, width)
    exit_row, exit_col = divmod(exit_at, width)
    if abs(start_row - exit_row) + abs(start_col - exit_col) == 1:
        return 1
    mask = int(chunk.translate(_TO_BITS), 2)
    # The first character of chunk is the most significant bit.
    frontier = 1 << (size - 1 - start_at)
    exit_bit = 1 << (size - 1 - exit_at)
    unvisited = mask ^ frontier
    depth = 0
    switches = 0
    # A frontier this small is cheaper to walk cell by cell, provided
    # enough of the maze is still ahead of it to pay for converting.
    narrow = max(2, size // 2000)

    while frontier:
        # Bit-parallel layers, checking the frontier width now and then.
        for _ in range(16):
            if not frontier:
                return -1
            depth += 1
            frontier = ((frontier << 1) | (frontier >> 1)
                        | (frontier << width)
                        | (frontier >> width)) & unvisited
            if frontier & exit_bit:
                return depth
            unvisited ^= frontier
        if switches >= 2:
            continue
        wide = frontier.bit_count()
        if wide > narrow or unvisited.bit_count() <= 150 * wide:
            continue
        switches += 1

        # Expand the unvisited mask into a byte grid.  Bit p of the mask
        # is chunk[size - 1 - p], so the expanded bits are reversed and
        # padded with a guard row at each end; a cell holding 1 is an
        # unvisited open cell and is cleared as soon as it is queued.
        raw = unvisited.to_bytes((size + 7) // 8, "little")
        expanded = b"".join(_EXPAND[byte] for byte in raw)
        grid = (bytearray(width)
                + bytearray(expanded[::-1][len(expanded) - size:])
                + bytearray(width))
        exit_pos = exit_at + width
        queue = []
        rest = frontier
        while rest:
            lowest = rest & -rest
            queue.append(size - lowest.bit_length() + width)
            rest ^= lowest

        # Cell-by-cell layers while the frontier stays narrow.
        head = 0
        while head < len(queue):
            if len(queue) - head > 32:
                break
            depth += 1
            level_end = len(queue)
            while head < level_end:
                pos = queue[head]
                head += 1
                neighbour = pos - 1
                if grid[neighbour]:
                    grid[neighbour] = 0
                    queue.append(neighbour)
                neighbour = pos + 1
                if grid[neighbour]:
                    grid[neighbour] = 0
                    queue.append(neighbour)
                neighbour = pos - width
                if grid[neighbour]:
                    grid[neighbour] = 0
                    queue.append(neighbour)
                neighbour = pos + width
                if grid[neighbour]:
                    grid[neighbour] = 0
                    queue.append(neighbour)
            if not grid[exit_pos]:
                return depth
        if head >= len(queue):
            return -1

        # The frontier widened again: pack the byte grid and the queued
        # cells back into integer form and resume bit-parallel layers.
        packed = bytes(grid[width:width + size]).translate(_TO_CHARS)
        unvisited = int(packed, 2) if b"1" in packed else 0
        frontier = 0
        for pos in queue[head:]:
            frontier |= 1 << (size - 1 - (pos - width))
    return -1


def solve(data):
    """Solve a whole batch: T, then per maze 'R C' and R grid rows."""
    newline = data.find(b"\n")
    total = int(data[:newline])
    pos = newline + 1
    answers = []
    for _ in range(total):
        newline = data.find(b"\n", pos)
        rows_text, cols_text = data[pos:newline].split()
        rows = int(rows_text)
        cols = int(cols_text)
        start = newline + 1
        end = start + rows * (cols + 1) - 1
        answers.append(str(solve_maze(data[start:end], cols)))
        pos = end + 1
    return "\n".join(answers) + "\n"


def main():
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as handle:
            data = handle.read()
        result = solve(data)
        stem = name[:-3] if name.endswith(".in") else name
        os.makedirs("/output", exist_ok=True)
        with open("/output/" + stem + ".out", "w") as handle:
            handle.write(result)
    else:
        import sys
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
