"""Make README math render the same on GitHub and GitLab (2026-12-17).

    python scripts/fix_readme_math.py FILE.md [...]       # rewrites in place, prints what changed

Inline  $x$        -> $`x`$       (both sites render it, and Markdown no longer eats _ * \\ inside)
Display $$ ... $$  -> ```math     (a fenced math block; a "+" or "-" at a line start is no longer a list)
Fenced code, inline code, escaped \\$ and math already in $`...`$ or ```math are left alone.
"""
import re
import sys

INLINE = re.compile(r"(\$`[^`]*`\$)|(`+)(.*?)\2|(\\\$)|(\$\$[^$\n]+\$\$)|(\$(?![\s$])([^$\n]*?[^\s\\$])\$(?!\d))")


def fix_line(line, n):
    def sub(m):
        if m.group(1) or m.group(2) or m.group(4):
            return m.group(0)
        if m.group(5):  # $$x$$ on one line: a display equation written inline
            n[1] += 1
            return "$`" + m.group(5)[2:-2].strip() + "`$"
        n[0] += 1
        return "$`" + m.group(7) + "`$"
    return INLINE.sub(sub, line)


def fix(text):
    out, n = [], [0, 0, 0]
    lines = text.split("\n")
    i, fence = 0, None
    while i < len(lines):
        ln = lines[i]
        st = ln.lstrip()
        if fence:
            out.append(ln)
            if st.startswith(fence):
                fence = None
            i += 1
            continue
        m = re.match(r"(`{3,}|~{3,})", st)
        if m:
            fence = m.group(1)
            out.append(ln)
            i += 1
            continue
        if st.startswith("$$") and not re.match(r"^\$\$.+\$\$\s*$", st):  # a $$ ... $$ block over lines
            ind = ln[:len(ln) - len(st)]
            body, first = [], st[2:]
            j = i
            if first.strip():
                body.append(first)
            j += 1
            while j < len(lines) and "$$" not in lines[j]:
                body.append(lines[j].strip())
                j += 1
            if j < len(lines):
                last = lines[j].strip().replace("$$", "")
                if last.strip():
                    body.append(last)
                out += [ind + "```math"] + [ind + b for b in body] + [ind + "```"]
                n[2] += 1
                i = j + 1
                continue
        if re.match(r"^\$\$.+\$\$\s*$", st):  # one-line display equation
            ind = ln[:len(ln) - len(st)]
            out += [ind + "```math", ind + st.strip()[2:-2].strip(), ind + "```"]
            n[2] += 1
            i += 1
            continue
        out.append(fix_line(ln, n))
        i += 1
    return "\n".join(out), n


if __name__ == "__main__":
    for f in sys.argv[1:]:
        s = open(f, encoding="utf-8").read()
        t, n = fix(s)
        if t != s:
            open(f, "w", encoding="utf-8", newline="\n").write(t)
        print(f"{f}: {n[0]} inline, {n[1]} inline $$, {n[2]} display blocks converted")
