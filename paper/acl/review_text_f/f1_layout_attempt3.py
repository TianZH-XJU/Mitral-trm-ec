import sys

path = sys.argv[1]
tex = open(path, encoding='utf-8').read()

NL = chr(10)

# Attempt 3a: footnotesize -> scriptsize for the remaining body tables (halt12, wall, depth, models).
repls = [
    ('\\footnotesize' + NL + '\\renewcommand{\\arraystretch}{0.92}' + NL + '\\caption{Threshold halting on the 256-example', 'tab:halt12'),
    ('\\footnotesize' + NL + '\\renewcommand{\\arraystretch}{0.92}' + NL + '\\caption{Halt/forced-$e_3$ median wall-clock ratio', 'tab:wall'),
    ('\\footnotesize' + NL + '\\caption{Forced exact match by depth, seed-averaged', 'tab:depth'),
    ('\\footnotesize' + NL + '\\caption{Architectures.', 'tab:models'),
]
for old, name in repls:
    n = tex.count(old)
    assert n == 1, (name, n)
    tex = tex.replace(old, old.replace('\\footnotesize', '\\scriptsize', 1), 1)

# Attempt 3b: uniform tighter caption skips on all 9 table environments.
# Insert after each \centering that begins a table environment.
out = []
count = 0
i = 0
lines = tex.split(NL)
n = len(lines)
while i < n:
    line = lines[i]
    out.append(line)
    if line == '\\begin{table}[t]' or line == '\\begin{table*}[t]':
        # expect \centering on the next non-empty line
        j = i + 1
        while j < n and lines[j].strip() == '':
            out.append(lines[j]); j += 1
        if j < n and lines[j].strip() == '\\centering':
            out.append(lines[j])
            out.append('\\setlength{\\abovecaptionskip}{3pt}')
            out.append('\\setlength{\\belowcaptionskip}{2pt}')
            count += 1
            i = j
        else:
            i = j - 1
    i += 1
assert count == 9, count
tex = NL.join(out)

open(path, 'w', encoding='utf-8', newline='').write(tex)
print('attempt3 applied: scriptsize on 4 more tables; caption skips on 9 tables')
